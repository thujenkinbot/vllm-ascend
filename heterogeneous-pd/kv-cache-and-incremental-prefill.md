# 昇腾 910B/C 与 950DT 异构 PD：输入 KV Cache 与增量 Prefill 技术分析

本文讨论 910B/C 承担 Prefill（P）、950DT 承担 Decode（D）时，同一段输入的 KV 怎样跨节点使用，以及卸载到 Host 内存或 SSD 后怎样跨请求复用。分析对象是可命中的输入前缀。上轮输出生成的 KV 按既定场景视为未命中，后续请求由 P 从实际命中边界继续计算。

建议保留 P 产生的原始精度 KV，由 D 按块生成适合本地 attention 算子的版本。P 使用原始版本做增量 Prefill，D 复用转换后的版本。两个版本属于同一输入前缀，可以有不同的命中长度和淘汰时间。本文以 [vLLM Ascend v0.30.0](https://github.com/vllm-project/vllm-ascend/tree/v0.30.0) 为源码基线，双版本缓存及跨格式转换属于设计方案。

## 1. 先确定交接的逻辑数据

假设一个请求有 9,216 个输入 token，P 已缓存前 8,192 个。P 为后面 1,024 个 token 做前向计算。对于全注意力层，这 1,024 个 token 的 query 仍会访问前面 8,192 个 token 的 KV。因此，P 要恢复可供自身算子读取的历史 KV。D 开始生成时，又要取得本次输入所需的完整历史。P 少算了多少 token，和 D 已经有多少可直接读取的 KV，是两个独立的量。

| 对象 | 需要回答的问题 | 典型字段 |
|---|---|---|
| 逻辑前缀 | 这块 KV 对应哪个模型、哪一段上下文？ | 模型及权重版本、父前缀哈希、本块 token、位置语义。启用适配器或多模态输入时计入相应身份 |
| 缓存表示 | 这些字节怎样还原成某层、某个 token 的 KV？ | cache group、层和组件、dtype、量化规则、块内布局、有效 token 区间、分片范围 |
| 物理副本 | 哪个可用副本保存了这种表示？ | HBM、Host 或 SSD 的位置、对象版本、长度和发布状态 |

同一逻辑前缀可以有 P 和 D 两种表示。同一表示从 Host 移到 SSD，只需保留原有字节和解释这些字节所需的元数据。设备地址、瞬时 block ID 和 rank 的本地分配编号只在一次加载或传输中有效，持久化对象使用逻辑坐标寻址。

## 2. 引擎适配：把 P 的 KV 放到 D 能正确读取的位置

### 2.1 块间寻址、块内重排和跨卡分片

| 差异 | 例子 | 所需操作 |
|---|---|---|
| 块间寻址 | 一个块有 96 字节有效载荷，相邻块的起始地址相差 128 字节 | 按源、目标各自的块表和字节步长寻址，复制有效区间。只有两端的有效区间都连续时才能合并复制 |
| 块内排列 | token 优先与 head 优先；MLA 的组件分区与逐 token 交错；普通排列与 NZ 分块排列 | 按逻辑坐标读取源元素，按目标算子要求写入。只改张量 shape 无法改变已存字节的顺序 |
| 块粒度和分片 | 两端 kernel block 覆盖不同数量的 token；一个 D rank 需要多个 P rank 持有的 KV heads | 先建立全局 token、层、head 到两端局部位置的映射，再拆块、拼块和重分片。存在复制 head 时需要识别副本 |

MLA 给出了同精度也无法整页直拷的实际例子。把两个 token 的压缩内容分量记为 N₀、N₁，位置分量记为 R₀、R₁。在 v0.30.0 对应的 MLA 路径中，A2/A3 的组件分区页面可表示为 `[N₀ N₁ | R₀ R₁]`，A5 的部分 FlashMLA 路径使用 `[N₀ R₀ | N₁ R₁]`。两页有相同的元素和字节数。把第一种页面原样交给读取第二种页面的算子，传输能够完成，attention 却会读错分量。具体布局取决于该层实际启用的 reader、writer 和 runner。[MLA 写入器对两种布局的校验](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/vllm_ascend/attention/mla_v1.py#L2290) · [Runner V2 的页面分配](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/vllm_ascend/worker/v2/attn_utils.py#L1774)

对普通 GQA，标准 backend 根据布局配置决定 head 轴和 token 轴的顺序。对混合注意力模型，还需分别取得各 cache group 的页规格。主 attention、滑窗、索引和压缩状态覆盖的 token 范围可能不同。应从实际分配的张量和算子接口提取组件偏移、各轴 stride、每页有效字节和物理页距。[标准 attention 的 KV shape](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/vllm_ascend/attention/attention_v1.py#L109) · [混合模型的缓存组与可恢复边界](https://docs.vllm.ai/projects/ascend/en/v0.30.0/user_guide/feature_guide/mooncake_hybrid_attention.html#reachability-and-session-lifetime)

### 2.2 数值转换由 D 的算子接口决定

以 P 侧 BF16、D 侧低精度 KV 为分析配置。D 读取 BF16 元素，按目标规则量化并打包，再将 KV 与 scale 写入 D 的历史缓存。目标格式需要细化到具体层和组件。例如 v0.30.0 的一个 MXFP8 attention 实现对 K 使用动态分组 scale，对 V 使用来自 checkpoint 的静态逐通道 scale，物理页依次包含 K、K scale、V、V scale。仅把 K/V 转成八位浮点数会遗漏两类 scale 及其布局。[MXFP8 缓存与算子接口](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/vllm_ascend/attention/attention_c8_mxfp.py#L475)

选用 FP4 时同样要落实到具体模型和组件。例如 DeepSeek-V4.1-Flash 的模型说明明确列出了 FP4 主 KV。做适配时，需要取得该路径的四位编码、半字节打包顺序、量化组、scale 和辅助状态定义。权重文件里的 FP4 标记只能说明相应权重的表示。[DeepSeek-V4.1-Flash 模型说明](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4.1-Flash.md#L18)

| 算子位置 | 输入和输出 | 实现要点 |
|---|---|---|
| 读取 P 缓存 | P 的物理页 → 指定 token 和组件的有效区间 | 记录融合写入器已经做过的变换，例如 RoPE，防止导入时重复执行 |
| 转换并写入 D | 有效区间 → D 的分页 KV、scale 和必要的辅助数据 | 在目标逻辑坐标下确定量化组。量化组横跨源分片时，动态 scale 的计算须覆盖整个目标组。更新尾块时保护同页已有数据 |
| D 继续读写 | 导入的历史页和本地追加页 → attention | 导入、追加两条路径使用相同的 slot 映射、编码、scale 语义和页布局，覆盖跨页后的第一次追加 |

纯重排应保持元素的位模式，量化会引入数值误差。P 保留原始 KV，使这份量化误差不进入下一轮增量 Prefill。评估 D 的误差时，要区分导入器的转换误差和 P、D 使用不同计算路径产生的模型数值差异。对同一份 P 缓存离线做目标格式转换，才能单独比较导入器。

跨端转换的前提是 P 保存了 D 所需的逻辑分量。若 D 的算子还需要独立索引、压缩器状态或草稿模型状态，应指明各分量由哪端产生、怎样交接或重建。缺失的模型状态无法通过转置或量化主 KV 补出。

### 2.3 跨节点传输与 D 侧转换

既定拓扑为 D 的 Host 网卡以 400G 接入交换机，P 可选 Host 或 Device 网卡。软件上先按用途安排三段内存：P 的源页、传输接收区、D 算子使用的目标页。两端表示不同时，接收区须能容纳**源表示**。例如 BF16 页比相应的 FP8 有效载荷大，接收地址不能直接指向一个仅按 FP8 输出大小分配的区间。

采用 Host 中转时，一条可分析的路径为 `P 源页 → P Host 缓冲 → 网络 → D Host 接收区 → D 设备侧转换 → D 目标页`。具备设备内存直接访问能力的端点可以减少对应的中转段。网卡在 Host 侧说明了网络端点的位置，设备页能否注册、哪个引擎负责搬运、远端写入对 NPU 何时可见，取决于具体传输栈。v0.30.0 多节点指南给出了 Host RoCE 端点配置。上述跨代网卡组合仍需实机确认。[多节点 PD 网络配置](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/features/pd_disaggregation_mooncake_multi_node.md#L126)

时序上有三个独立完成点。P 算子完成源页写入后可发送，传输完成后 D 可启动转换，转换完成且目标页对计算流可见后 D 才能运行 attention。P 源块被所有读方释放前须保持有效。外部缓存对象另有写入完成点，D 可以消费已经就绪的 HBM 页面，下一请求只能命中已完整发布的池对象。

## 3. 输入缓存卸载：保存原始表示与派生表示

在 P 保留较高精度、D 使用低精度 KV 的部署中，有三种存储选择。

| 存储选择 | 下一次增量 Prefill | 下一次 Decode | 代价 |
|---|---|---|---|
| 只存 P 表示 | 直接恢复原始精度历史 | D 的本地副本冷却后，重新加载并转换需要的历史 | 每次冷恢复都要为同一批历史块做转换 |
| 只存 D 表示 | P 要么反量化并接受近似历史，要么从更早的原始前缀重算 | 直接恢复 D 的历史 | 原始 BF16 量化时丢失的信息无法通过升回 BF16 恢复 |
| P 原始表示＋D 派生表示 | P 按原始精度恢复 | D 优先恢复自己的版本，仅转换缺失区间 | 多占一份 D 存储；索引、写入、淘汰按版本管理 |

**本文采用第三种。** P 产生原始块后即可发布 P 版本。D 首次需要某块时，从本轮 P 传输或 P 缓存读取，转换成功后供本轮消费，并把转换结果按 D 格式写入池。D 副本丢失可以重新派生。P 原始副本被所有存储层淘汰后，再次需要精确的增量 Prefill 时，从仍可恢复的 P 前缀边界重算。这样可以独立调整两种副本的保留时间。

### 3.1 Host 与 SSD 的职责

| 层级 | 保存内容 | 使用方式 |
|---|---|---|
| P、D 各自的 HBM | 已装入算子工作集的本地表示 | 当前请求可以直接消费。设备块释放后，外部版本仍可命中 |
| Host 内存池 | 热的 P 原始块和 D 派生块 | P 读自己的历史；D 命中直接加载，D 未命中时可从 P 对象派生。转换中的临时接收区单独管理 |
| SSD | 值得保留的冷块，携带相同的版本标识和元数据 | 经池后端恢复到 Host 或设备。升降层沿用原有编码。D 副本是否落盘可以按复用情况独立设置 |

一次存储 PUT 产生可复用副本，释放请求的设备页则由引擎决定。跨请求前缀复用依赖前者。另一种需求是在单个 Decode 请求运行期间让完整历史常驻 Host，每一步只调入需要的行；这涉及不同的调度器、读算子与工作缓冲。v0.30.0 特定的 Sparse Decode Offload 路径明确排除 950PR/DT，评估普通池化/SSD 存储时应分别记录两种能力。[Sparse Decode Offload 设计与产品限制](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/developer_guide/Design_Documents/layerwise_and_sparse_kv_cache_offloading.md#L69)

估算容量时，以**实际编码后的每块字节数 × 各层保留块数**分别计算 P 和 D。举例而言，BF16 与 FP8 的纯元素载荷分别为每元素 2 和 1 字节；不同 KV 分量的精度、scale、索引、padding、复制分片和两版本各自的保留比例，都会改变最终容量。转换期间还需要源接收区和目标页同时驻留，这部分按同时在途的块数单列。

### 3.2 标识、发布与失效

建议将查找分两级。第一级按模型版本和**完整前缀关系**定位逻辑块。两个请求即使当前块的 token 相同，只要此前上下文不同，其 KV 就不可互换。第二级按所需表示找副本。D 表示应包含来源 P 表示版本，以及 D 的编码、scale 方案和布局版本，避免量化策略更新后继续读取旧数据。部署身份和缓存隔离域沿用引擎的前缀复用规则。

对象键可以由“模型与适配器版本、前缀块哈希、cache group、逻辑层或分片、表示版本”组成。物理地址通过对象描述在加载时解析。静态量化参数应引用可校验的 checkpoint 或参数版本；动态 scale 与生成它的块一起保存。Mooncake 的部分混合缓存键已含 layout digest，覆盖 TP 大小、组成员和页大小等字段。该摘要的用途是隔离布局，双版本索引仍需记录数值编码与派生关系。[混合缓存对象格式](https://docs.vllm.ai/projects/ascend/en/v0.30.0/user_guide/feature_guide/mooncake_hybrid_attention.html#group-aware-objects-and-range-offsets)

实现中有四处需要明确所有权：

- **发布。** 写入方先完成该版本所需组件和元数据，再提交可读标记。多个分片分开写时，调度器在所需分片齐全后才延长可恢复前缀。D 写池失败不影响已发布的 P 版本。
- **并发。** 同一 P 块可能被多个 D 请求同时命中。按逻辑块和 D 表示版本合并转换，或允许重复计算并以幂等方式提交。等待方只取得已完成对象。
- **尾块。** 当前请求可以在 HBM 中使用有效 token 尚未填满的块。首版建议仅把完整、不可变的块发布为跨请求前缀。实际提交粒度以对应 cache group 为准；跨量化组的尾部需要补全或重建对应编码组。
- **淘汰与升级。** 读、传输和转换期间持有源块引用，完成后才可回收。淘汰 D 副本只使该版本失去命中资格。模型语义变化时隔离全部相关对象；仅 D 布局或量化规则变化时，保留可用 P 原始块并生成新的 D 版本。[池中 MLA 对象的布局升级要求](https://docs.vllm.ai/projects/ascend/en/v0.30.0/user_guide/feature_guide/kv_cache_pool_ascend_store.html#upgrading-pools-with-strided-mla-caches)

## 4. 部分命中时，P 和 D 各做多少工作

以下沿用 9,216 token 的例子，假定全注意力、连续前缀、示例区间均按缓存块对齐。数字表示输入 KV 的覆盖量。引擎为得到最后一个 token 的 logits、恢复特殊状态或满足投机路径而保留的重算尾部，需另行计入。

| P 可恢复前缀 | D 可恢复前缀 | P 做 Prefill | D 接手请求时的操作 |
|---:|---:|---|---|
| 8,192 | 8,192 | 计算末尾 1,024 | 加载或复用已有 8,192，只转换新增 1,024 |
| 8,192 | 6,144 | 计算末尾 1,024 | 复用 D 的 6,144，从 P 历史补 2,048，再转换本轮新增 1,024 |
| 8,192 | 0 | 计算末尾 1,024 | D 冷恢复，历史和新增合计转换 9,216。后续同一前缀可命中已发布的 D 版本 |
| 6,144 | 8,192 | 从 P 边界起计算 3,072 | D 可继续复用来源与版本匹配的 8,192，只接收其后 1,024。P 多算的区间用于恢复 P 自己的计算上下文 |

第二行说明了调度器需要分别下发的三个区间。取左闭右开区间，D 先从自己的副本恢复 `[0, 6144)`，从 P 已保存的输入块取得 `[6144, 8192)`，再接收 P 本轮计算的 `[8192, 9216)`。后两段都在 D 侧转换。若 P→D 连接器按整段 prompt 发起拉取，还需将上述缺失区间传给连接器，否则“D 池命中”仍会伴随重复搬运。

在这个简化模型中，设输入长度为 T，两端连续可恢复前缀分别为 Hₚ、Hᴅ。P 新算量为 T−Hₚ，D 待生成目标表示的量为 T−Hᴅ，其中来自已缓存 P 历史的量为 max(Hₚ−Hᴅ, 0)。这里计算的是**需要做格式转换的 token 覆盖量**。从 SSD 提升已命中的 D 表示仍有 I/O，但没有相应的量化或重排工作。

对滑窗、压缩 KV、递归状态和投机模型，应先由各 cache group 给出本次执行所需的可用区间或状态快照，再计算共同可恢复边界。只命中主 attention 的历史页，不能代表同一位置的索引或草稿状态已就绪。现有 AscendStore 调度代码对完整 prompt 命中、EAGLE 尾部及私有压缩状态已有专门处理。接入双版本后，应沿用其重算边界。[前缀命中与尾部处理](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/pool_scheduler.py#L596)

## 5. 现有代码可以承担哪些工作

| 模块 | v0.30.0 已有行为 | 异构方案的适配点 |
|---|---|---|
| [Mooncake 页面传输](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/vllm_ascend/core/kv_cache_interface.py#L92) | 部分 MooncakeV2 pull 路径按整页传输 MLA。源码明确说明原始页没有区分组件分区和逐 token 交错的标识 | 在建立传输计划时比对源/目标表示，分别选用直接写入或接收后转换。原始页面的长度和步长不足以完成该判断 |
| [AscendStore 读写池](https://docs.vllm.ai/projects/ascend/en/v0.30.0/user_guide/feature_guide/kv_cache_pool_ascend_store.html#kv-transfer-config-common-parameters) | D 的读池和写池是独立开关，默认均关闭。文档给出 MLA 的 D 写池用法。该版本文档将 Mooncake/Memcache 的逐层模式限定在 P 端 | 复用支持路径的读写与分层存储接口，为转换完成的输入块分配 D 版本的键，并在完成事件之后发布。输出增量的保存开关解决另一项需求 |
| [调度与连接器组合](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/vllm_ascend/distributed/kv_transfer/ascend_multi_connector.py#L180) | 组合连接器从被选中的数据提供方取得匹配范围，并对特定草稿及抢占路径做单独处理 | 用一个请求级计划协调 D 池加载、P 历史补齐、P 新算交接，给每段指定唯一写入方并汇合完成状态。仅组合两个 connector 不能表达上述三区间计划 |
| [模型 runner 与 attention backend](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/vllm_ascend/worker/v2/attn_utils.py#L1774) | runner 按层构造目标缓存视图，reader/writer 对设备、精度和布局各有约束 | 从实际层实例生成格式描述。按需补充源页解包、量化、重排和目标页写入算子。对主模型和草稿层分别登记 |
| [Host/SSD 池后端](https://docs.vllm.ai/projects/ascend/en/v0.30.0/user_guide/feature_guide/kv_cache_pool_ascend_store.html) | 支持的后端可为池对象提供外部容量和卸载策略，对象格式变化时要求隔离或失效旧对象 | P、D 表示分别命名、定位和淘汰。保持对象的来源和发布状态跨层一致；D 副本淘汰后可由 P 补回 |

## 6. 选定模型后需要补齐的分析材料

下一轮分析适合围绕一份**逐层缓存规格表**和一份**部分命中请求的读写计划**展开。前者决定转换是否可实现，后者决定引擎和缓存池各改哪一处。

| 待确定事项 | 要取得的材料 | 可据此作出的判断 |
|---|---|---|
| 模型及缓存语义 | 同一模型和权重版本下，P/D 的 attention backend、主 KV、位置分量、索引、草稿及压缩状态清单 | 哪些直接复用、哪些需要转换、哪些需要额外导出或重建 |
| 两端实际物理规格 | 每种层各取一份运行时 dtype、shape、stride、组件 offset、物理页距、分片和量化组描述 | 转换粒度、地址映射、临时缓冲，以及目标算子能接受的输入形式 |
| 量化参考 | D 的实际 KV 编码器、静态 scale 来源、动态 scale 算法及分组边界 | 对同一 P 源张量，区分重排错误、scale 错误与预期量化误差 |
| P→D 传输路径 | 两端设备、网卡和 Host 缓冲的注册能力、连接器支持的拓扑、事件与源页释放条件 | 400G Host 接入下采用哪条数据路径，以及转换和发送的所有权 |
| 缓存池与调度 | 目标模型使用的池后端、提交粒度、匹配边界、D 读写权限以及多 connector 的选择规则 | D 冷恢复、部分命中和并发转换时，谁读取旧块、谁写目标页、何时可以发布 |
| 存储预算 | 各 cache group 实际字节数、冷热前缀分布、Host 和 SSD 的可用空间 | P 原始块与 D 派生块各保留多久，哪些 D 副本值得落盘，哪些允许下次重建 |

其中优先级最高的是查清两端各层的**逻辑分量是否齐全**，以及 950DT 实际 reader 接受的**数值和页面表示**。两者确定后，才能把工程量具体分到转换算子、跨节点传输、池对象索引和请求调度四个位置。
