# Qwen3.8-Flash-Next 在 910B 上 Prefill 与 950DT 上 Decode 的适配方案

**910B Prefill → 950DT Decode 可以按 §5.2 的完整典配进入联调。当前证据支持复用现有模型和传输实现，尚不足以判定异构典配已经达成。** 从首次端到端请求到性能验收，两端都开启前缀缓存、三 token MTP、异步调度、专家并行和 Engram CPU offload。P 以 eager 执行，D 以 `FULL_DECODE_ONLY`、静态 kernel 和重计算调度运行。同一组服务须能连续处理首次请求、复用共同前缀、重复完整输入，并在不同 D 副本和并发压力下继续正确生成。[官方基础 PD 示例][tutorial]

## 明确需要的适配

下表列出当前工作区相对 vLLM `v0.32.0` 和 vLLM-Ascend `v0.32.0rc1` 的改动。部署使用一组固定的权重 revision，保留 §5.2 的热前缀、三 token MTP、异步调度、P eager 及 D 图模式。

| 落点 | 已实现的改动 | 对应的故障或约束 |
|---|---|---|
| 启动配置 | P 加载 INT W4A8，使用 TP4/PP2/DP1。D 加载 MXFP W4A8，使用 TP2/PP1/DP2。统一服务名和 tokenizer，按主机配置 Mooncake 地址和网卡。两侧显式设置 QSA KV、SSM 为 BF16，Mamba 为 `align`。对外上下文取共同上限 141312。[启动器](../../examples/disaggregated_prefill_v1/qwen38_heterogeneous_pd.py) · [两机启动命令](../../examples/disaggregated_prefill_v1/README.md#qwen38-flash-next-on-910b-prefill-and-950dt-decode) | 直接拼两侧同构命令会带入错误的对端拓扑，本地标签的 D 命令还可能采用 FP32 SSM |
| D 前缀复用与补拉 | D 在首次计算块哈希前校验 P 的提交长度，将权重切换位置编码到跨过边界的第一个块。父哈希把这个区分传到后续块，同源的完整前缀页继续共享。各组命中不一致且最深命中已到交接点时，先取得共同恢复点，再决定补拉或 ACK。[前缀哈希](https://github.com/thujenkinbot/vllm/blob/756f20adaf7c261eecaf500ce5e7f52563fd0ce1/vllm/v1/core/kv_cache_utils.py) · [调度器](https://github.com/thujenkinbot/vllm/blob/756f20adaf7c261eecaf500ce5e7f52563fd0ce1/vllm/v1/core/sched/scheduler.py) · [Mooncake 入参](../../vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/connector.py) | 跨轮复用可能把 D 生成的 MXFP 历史当作 P 的 INT 历史。按最深组过早 ACK 还会让 D 本地算掉本应由 P 提供的缺口 |
| Mooncake V2 按组寻址 | 源表使用 P 发布的组号，目的表使用 D 的组号。按两端组号和页规格复用地址映射，按每个注意力组实际缺页的逻辑位置读到 P 的提交边界。[接收端实现](../../vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/pull_worker.py) | 已用错序的源组表和不同深度的组命中复现寻址问题。这项修改复用现有按层选 PP、按 head 选源和 GDN 分片拼接 |
| D 抢占回 P | 重计算调度器返回本次已确认输出的 token IDs 和剩余预算。示例代理保留原始输入，P、D 都在渲染后追加已确认后缀。支持单生成请求的 chat/completions 流式、非流式和连续重试。推测后被拒绝的 token 不计入续跑历史。[重计算调度器](../../vllm_ascend/core/recompute_scheduler.py) · [输入渲染](https://github.com/thujenkinbot/vllm/blob/756f20adaf7c261eecaf500ce5e7f52563fd0ce1/vllm/renderers/online_renderer.py) · [代理](../../examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py) | 上游示例按 chunk 计数并把文本拼入首条消息。多轮对话、分词边界或一个 chunk 包含多个 token 时，会改变续跑位置和剩余预算 |

### 本地验证结果

共 **626 项通过，2 项跳过**。Ascend 的 Mooncake V2、调度、Qwen 缓存和 MTP 相关回归为 546 项通过，代理为 37 项通过，vLLM 前缀与分配为 21 项通过，OpenAI 渲染和响应为 22 项通过。跳过的一项需要真实 Ascend NPU 写入 QSA 缓存，另一项依赖当前 vLLM 标签没有的 `vllm.v1.core.kv_cache_planning` 模块。

- 用真实 vLLM 块哈希和缓存管理器覆盖远端接收前后发布、相同切换点复用、跨轮延长输入和 D 本地请求隔离。注入 `N=1793`、最深命中 1792、共同命中 896 后，修正版补拉 896，完整命中仍走直接 ACK。[缓存发布测试](https://github.com/thujenkinbot/vllm/blob/756f20adaf7c261eecaf500ce5e7f52563fd0ce1/tests/v1/core/test_prefix_caching.py) · [交接与调度测试](../../tests/ut/kv_offload/mooncake_v2/test_pull_scheduler.py)
- 在 CPU 内存中执行接收端生成的 GDN 拷贝计划，分别重建两个 D TP rank 的 conv 和 SSM。每个目的 rank 的单层共 38 段、847872 字节，与按 Q/K/V 和 V head 独立拼出的张量逐字节一致。另覆盖 P/D 组序不同和部分页命中。[接收端回归](../../tests/ut/kv_offload/mooncake_v2/test_pull_worker.py)
- 用本版本的 serve 参数解析器核对两侧启动配置。用本地 HTTP 服务覆盖 SSE 分片、一次返回多个 token、连续抢占的后缀与预算，以及 P 未发布交接时的失败响应。[启动参数测试](../../tests/ut/kv_offload/mooncake_v2/test_connector.py) · [代理测试](../../tests/ut/proxy/test_load_balance_proxy_server.py)

真机验收仍按 §6 执行，重点是 950DT 从两个 910B PP 阶段读设备内存，target/draft 各状态的实际布局和就绪时序，开启 MTP 时 D 图的实际回放，以及混合权重精度与吞吐。

## 1. 910B Prefill 与 950DT Decode 的部署拓扑

本地 vLLM 为 `5df63a7203cd`（`v0.32.0`），vLLM-Ascend 为 `24487f4f48ee`（`v0.32.0rc1`）。取教程 §5.2 的 910B Prefill 配方和 950DT Decode 配方，组成下表的异构部署。官方配方要求同一 PD 服务的两端加载同一份 checkpoint。这里采用两套权重，属于对该配方的扩展。[在线 §5.2][tutorial] · [本地标签 §5.2][tagdoc]

| 角色 | 硬件和权重 | 并行配置 | 单个请求涉及的设备 |
|---|---|---|---|
| Prefill | 8 卡 910B（A2），INT W4A8 | TP4 × PP2 × DP1 | 两个流水线阶段各有四个 TP rank，每个阶段提供本阶段所持层的状态 |
| Decode | 4 卡 950DT，MXFP W4A8 | TP2 × PP1 × DP2 | 每个请求选中一个 DP 副本。该副本内两个 TP rank 分别从 P 的两个阶段拉取所需状态 |

910B P 的上下文上限为 141312，950DT D 为 143360。沿用这对配方时，输入加输出的对外上限取 141312。P/D 的 batch token 预算分别为 8192/4096，`--max-num-seqs` 为 32/64，两端的 `--gpu-memory-utilization` 均为 0.90。将分块 Prefill、长上下文与目标并发纳入容量和性能验收。[在线教程][tutorial] · [标签部署命令][tagdoc]

**配置中最容易漏的是 SSM dtype。** 本地 950DT 的 §5.2 命令启用了前缀缓存，但省略了 Mamba 模式和 SSM 精度。在线配方显式给出了这两项。两份 checkpoint 的 `text_config.mamba_ssm_dtype` 都是 `float32`。Qwen4Exp 调用 Qwen3.5 的配置逻辑，`--mamba-ssm-cache-dtype auto` 会采用该字段，而显式值优先。前缀缓存开启时模式可自动选到 `align`，这不会把 FP32 的 SSM 改成 BF16。原样拼本地 P、D 命令会形成 BF16→FP32 的状态差异。典配应在两端明确传入 `--mamba-cache-mode align --mamba-ssm-cache-dtype bfloat16`，并核对启动后的实际 spec。[SSM 参数解析][ssmconfig] · [Qwen4Exp 配置入口][modelconfig] · [线上与标签配方差异][tagdoc]

### 启动配置的修改位置

| 项目 | 全程使用的典配与异构参数 |
|---|---|
| 镜像与权重 | P 用 `v0.32.0rc1-a2` 和 `Eco-Tech/Qwen3.8-Flash-Next-w4a8`，D 用 `v0.32.0rc1-a5` 和 `Eco-Tech/Qwen3.8-Flash-Next-w4a8-mxfp`。均使用 `--quantization ascend`、`VLLM_USE_V2_MODEL_RUNNER=1`，分别固定镜像 digest、代码提交与权重 revision |
| 模型与请求 | 给两端相同的 `--served-model-name`，固定 tokenizer、词表与特殊 token、chat template、processor、RoPE、是否为纯文本模式。代理把原始请求发给两端，交接依赖一致的 token IDs、位置和多模态输入处理 |
| 并行与计算 | 两端均启用 `--async-scheduling --enable-expert-parallel`，保留 FlashComm1、CPU 绑核、共享专家 DP 和多流重叠。P 用 `--enforce-eager` 和 `enable_prefill_mc2=true`。D 用 `FULL_DECODE_ONLY`、`enable_npugraph_ex=true`、`enable_static_kernel=true` 和 `recompute_scheduler_enable=true`。沿用角色原配方的其他算子开关，PCP=DCP=1 |
| Engram | 两端启用 CPU offload。P 为 `dp_shared_memory=false`，D 为 `true`。D 的两个 DP 副本位于同一主机和共享内存命名空间，分别持有本副本的请求缓存 |
| Mooncake | 两端都用 `MooncakeConnectorV2`。P 为 `kv_producer`，D 为 `kv_consumer`。两端的 `kv_connector_extra_config` 均开启 `heterogeneous_weights` 并声明 `{"prefill":{"dp_size":1,"tp_size":4,"pp_size":2},"decode":{"dp_size":2,"tp_size":2}}`。按实际启动的 TP/PP/DP 和 worker 握手核对层与 rank 的路由 |
| API 与网络地址 | 可分别保留 P API 25568 / KV 基端口 32600、D API 8092 / KV 基端口 30100。代理指向两个真实主机地址。每端设置自己的服务 IP、网卡与可见设备，按实际映射填写。一个 D API 管理两个 DP 副本。控制端口包含 rank 偏移，另需放通 TE 实际发布的 RPC 端口 |
| 前缀缓存 | 两端均设 `--enable-prefix-caching --mamba-cache-mode align --mamba-ssm-cache-dtype bfloat16`。启动器显式指定 `--kv-cache-dtype bfloat16`，与教程的 `auto` 目标一致。保留 P 的增量 Prefill 和各 D 副本的本地复用 |
| MTP | 两端的 `--speculative-config` 均含 `method=qwen3_5_mtp`、`num_speculative_tokens=3`。同一配置中的 `enforce_eager` 在 P 为 `true`，在 D 为 `false`。验收包括 D 在可捕获的形状上实际回放图和验证 draft 的记录 |

ModelSlim 按层分派两套 W4A8 权重。路由专家在 P/D 分别走 INT4×INT8、MXFP4×MXFP8，QSA 的 Q/K/V/O 和 indexer 投影分别走 INT8、MXFP8。MTP 的五个对应投影在 P 侧量化，在 D 侧保留浮点。两份已缓存的 `config.json` 的 SHA-256 均为 `889658f2508e8c61d409b02e70e0d78d8d4452ec65aaafbe129805d213d2e74b`，该摘要仅覆盖配置文件。每台机器加载自己的权重、scale 和 PLE 查表数据，约 102.4 GB 的 PLE 嵌入表是本地模型资源。[两套权重的张量对比](qwen38-w4a8-comparison.md) · [分片头与量化清单分析](qwen38-a2-a5-weights.md) · [ModelSlim 分派][modelslim]

### §5.2 其余特性对异构适配的影响

在上述 910B P、950DT D 配方下，节点内算子、MoE 通信和编译开关大多可沿用原值。它们会影响时延、吞吐、显存及实际执行分支。Mooncake V2 交接的是按层注册的持久状态，按源和目的端的组、地址、页距和形状规划远端读。是否需要改连接器，取决于这些状态的表示、分片、恢复边界或就绪时机是否改变。[两端配方][tutorial] · [握手字段][meta] · [worker 注册][register]

| 特性与典配值 | 对这组异构部署的判断 |
|---|---|
| EP、FlashComm1、共享专家 DP、共享专家多流重叠均开启 | 专家权重、token 分发及归并都在各自服务的并行组内处理。两端均为 EP4，P 的两个 PP 阶段各有自己的专家组。Ascend 对 TP+EP 的序列并行支持 DP1。D 启用序列并行或共享专家 DP 时，图捕获尺寸还要按本端 TP2 对齐。保留原配方并核对有效图尺寸、实际回放及吞吐，无需跨机交换专家权重或对齐两端局部激活形状。[Ascend 序列并行条件][sp-ascend] · [共享专家分派][shared-moe] · [图尺寸过滤][graph-sizes] |
| P 的 `enable_prefill_mc2=true`，两端 `enable_fused_mc2=0` | Prefill MC2 开关参与计算本地通信容量。910B 的普通 MoE 选择器还要求 EP 规模至少 16、每设备专家数至多 24。此处 EP4、512 个路由专家，即每设备 128 个，按该选择器走 `ALLGATHER`。保留开关，以实际分派为性能基线。若另开 fused MC2，当前配置逻辑会关闭共享专家多流重叠。[A2 的通信策略][a2-policy] · [容量和选路][mc2-choice] · [开关互斥][moe-flags] |
| 两端 CPU 绑核、Engram CPU offload 开启，Engram 共享 P 关、D 开 | 绑核与 Host 查表属于本地资源配置。D 共享查表权重要求本地 DP 副本位于同一节点和共享内存命名空间，且 ETP=TP。核对 D 加载日志里的 `shared=True` 和 Host 内存。跨机已有独立适配点是 PLE 的请求级短卷积状态和续算所需的 token 历史，详见 §2。[PLE Host 表的共享条件][ple-share] · [绑核与 Host 注册内存][cpu-bind] |
| 两端 `fuse_norm_quant=false`，P eager，D 图扩展和静态 kernel 开启、`enable_super_kernel=false` | norm/quant 融合与 super kernel 均沿用既定关闭值，无需增加传输格式。D 应显式保留 `enable_super_kernel=false`，本版若省略该键，会取显式给出的 `enable_static_kernel` 值。D 的图回放仍须验证异步拉取完成后的首次读取，以及 MTP 接受或拒绝后的下一步，详见 §3。[编译配置的缺省联动][kernel-flags] · [QSA 图元数据][qsa-graph] |
| 本地运行参数与网络参数 | HCCL 缓冲、线程数、batch 预算和 HBM 利用率按角色保留，分别影响节点内通信、容量和 D 抢占频率。跨机服务地址、网卡、Mooncake 拓扑和 TE endpoint 要按真实机器配置，950DT 同机示例的地址不能直接套用。D 命令中的旧环境变量 `VLLM_ASCEND_ENABLE_MLAPO` 在该版本已由 `enable_mlapo` 替代，本模型的 QSA 路径仍按 §2 的状态规格处理。[配置迁移说明][mlapo-config] · [跨机传输配置][net] |

前缀缓存、Mamba 模式与 dtype、MTP、异步就绪、D 抢占回 P，以及 TP/PP/DP 分片和选源直接参与请求交接，适配与验收见 §2–§6。若另外采用同一页面 §5.5 的三级缓存池，持久化和重放的状态范围会改变，需要按该配方另行分析。[基础 PD 与池化部署][tutorial] · [池化恢复说明][pool]

## 2. 一次请求需要交接什么

原始输入为 N 个 token 且 N>1 时，冷、热请求都以 **N−1** 为 P 发布状态的边界。§5.2 的代理向 P 发出 `do_remote_decode=true`、`max_tokens=min_tokens=1` 的请求。V2 发现 Mamba 状态组，会在 P 查本地前缀前截掉最后一个输入 token 并重建哈希。P 从自己的可恢复前缀续算，将状态发布给 D。代理保留原始输入，只附上 P 返回的 `kv_transfer_params`。D 可复用兼容的本地前缀，并在所需状态就绪后计算第 N 个输入 token 的 logits，产生客户端看到的第一个输出。P 响应里的 `last_token_id` 不应追加到原始输入。N=1 走独立分支，单列验证。[代理请求构造与转发][proxy] · [P 截断和各组导出规则][sched-base] · [D 匹配、P 发布与 ACK][sched-pull]

下表按实际消费数据的层列出交接内容。尺寸由两份 checkpoint 的共同配置和已固定源码推导。表中 GDN/PLE 使用默认 SD 卷积轴序、BF16、MTP=3，块 ID、页偏移和 manager block 大小仍取每个 worker 实测值。[模型状态规格][state] · [Runner V2 缓存视图][views] · [QSA 混合页规划][slab]

| 状态 | 源和目的的实际表示 | V2 的处理和适配重点 |
|---|---|---|
| 主模型 12 个 QSA 层的 K、V | 全局 2 个 KV head，head dim 256。TP2 和 TP4 均为每 rank 1 个 KV head。BF16，内核页 128 token，单 rank 每页 K、V 各 64 KiB，页内依次放 K、V，再分别暴露带步长的视图 | 复用按全局 head 区间选源和各端 block stride 寻址。TP4→TP2 时同一 head 有两个可选 P 副本，取一份。单 head 的 NHD/HND 字节等价，V2 对该特例有显式检查。导入已处理过的 K 保留原位模式 |
| 每个 QSA 的 raw indexer | `CircularBufferSpec`，每请求每层一个 ring，跨 TP 复制。宽 128 的 BF16 原始 key。启用 MRoPE 时每行另存三个精确的 INT64 位置，以 BF16 容器别名保存，行宽为 140 个 BF16 单元。压缩比 4，MTP=3 时环容量为 8 行 | V2 挑一个副本，整环传输，校验两端形状。保留位置尾部的字节和按绝对 token 位置回绕的语义。跨请求前缀命中时此环有私有生命周期 |
| 每个 QSA 的 compressed indexer | `MLAAttentionSpec(tokens_per_state=4)`，每完成 4 个 token 存一个归一化并按组首位置做过 RoPE 的 BF16 key，单 head、宽 128。每个 128-token 内核页有 32 行，共 8 KiB。主 KV 与 compressed 共享逻辑块表，物理区间分开 | V2 按复制的单 head、有效页长和两端页距拉取。D 用自己的 query 重新做 top-k。传输对象是历史压缩 key 和尚未闭合的 ring；本轮 top-k 索引是计算临时量 |
| 36 个 GDN 层的 conv 和 recurrent/SSM | 每层有两份状态。conv 有 6 行，TP4 每行 2560 元素，TP2 为 5120。SSM 按 `[本地 V heads, Dv, Dk]` 存放，TP4 为 `[12,128,128]`，TP2 为 `[24,128,128]` | V2 按行分别拼 Q/K/V 三段卷积历史，再按 V head 拼 SSM。取 P 的已提交状态块，写 D 的提交位置，预留 speculative 尾块。若程序设置了 DS 卷积布局，需要单独验证或改回 SD；当前不等 TP 的地址算法按行拆投影 |
| PLE 短卷积 | 一份 TP 复制的 `MambaSpec` 状态，私有存储。宽 `4 × 2560 = 10240`，历史 `(4−1) × 3 = 9` 行，MTP=3 时容量 12 行。Ascend 的 PP 路径在首阶段使用 PLE | V2 依据 `tp_replicated` 拉取一个完整副本。两端保留各自的 n-gram 表，D 还要有一致的历史 token IDs 才能继续查表 |
| 第 1 个原生 MTP 层 | 运行时位于主模型 48 层之后，checkpoint 用 `mtp.layers.0`。该层为 full attention，需核对其 QSA 主 KV、raw、compressed 三类 owner。P 的本地 drafter 位于最后一个 PP 阶段 | 复用 Ascend 的层名和量化映射，核对 D 所需的每个 draft owner 都在 P 握手表中。D 用本机 draft 权重提议、用 target 验证。隐藏向量等本步临时量与已注册的持久 cache owner 分开核对 |

QSA 构造器只接受 `auto` 或 `bfloat16`，并拒绝 KV 量化方案。因此 §5.2 的两套 W4A8 没有引入 BF16→FP8 主 KV 转换。GDN 的某些算子内部会转置最后两轴，再按缓存约定转回；本模型的 Dk、Dv 同为 128，只查 shape 会漏掉转置错误。indexer raw 中的 INT64 也不能按浮点值重新编码。[QSA 构造器][qsa] · [raw 与 compressed 规格][raw] · [Ascend indexer 更新][idx] · [GDN 写回][gdn] · [MTP 与 PP][mtp]

## 3. 连接器能复用什么，需要补什么

**先复用现有 pull 数据面。** `MooncakeConnectorV2` 注册到 `kv_p2p/mooncake/connector.py`。worker 从 runner 绑定的视图发布层名、组号、地址、block shape、页距、有效长度和 manager/kernel 页倍率。P 的 scheduler 汇总各 PP/TP worker；D 以层名找源 PP，以各组块 ID 找源页，最后发起 `batch_transfer_sync_read`。P 延迟释放块，D 聚合各 worker 完成事件后回 ACK。V1、Hybrid、Layerwise 文件里的同名类和限制不能直接套用到这条调用链。[注册入口][registry] · [视图注册][register] · [PP 握手与释放][sched-pull] · [读取与失败上报][pull]

**TP4→TP2 时，QSA 可以二选一，GDN 必须取齐两片。** 下表的 P0–P3 是持有该层的 910B 流水线阶段内的 TP rank，D0/D1 是被选中的 950DT 副本内的 TP rank。[V2 接收端][pull]

| 950DT 目的 rank | 主 QSA K/V 的来源 | GDN conv 和 SSM 的来源 |
|---|---|---|
| D0 | P0 或 P1，均持有全局 KV head 0 | P0 和 P1，各提供一片 |
| D1 | P2 或 P3，均持有全局 KV head 1 | P2 和 P3，各提供一片 |

按真实模型维度，用当前 `pull_worker.py` 的选源和地址函数做主机侧核算。在模拟地址、两端 BF16、MTP=3、一个已提交状态块的条件下，每个 D rank 的单层 GDN 目标由 38 段覆盖，共 847872 字节，有效区间无洞、无重叠。仅将 D 的 SSM 改为 FP32，地址函数即报 `Mamba state TP ratio mismatch`。设备内存注册、远端读回和数值精度仍须实机验证。[地址实现][gdnmap] · [分片单测][tests]

| 优先级 | 适配位置 | 具体方案与触发条件 |
|---|---|---|
| 联调前 | 配置与 worker 握手 | 导出每层的完整名称、target/draft、组号和 spec、组件、实际 dtype、shape、内层 stride、页距/有效字节、逻辑/内核块大小、压缩比、TP 分片或副本，以及两端实际 SSM/conv 布局。按逻辑组件比较，允许地址、容量、页距和合法分片不同。建立获准混用的 P/D 权重 revision 对，同时校验 tokenizer/processor 与模型语义配置 |
| 可选的自动校验 | `mooncake/metadata.py`、`base_worker.py`、`pull_scheduler.py`、`pull_worker.py` | 握手已检查长度与 shape。固定部署可先用两端清单比对实际 dtype、轴序、ring 位置编码、页规格和获准的权重组合。如需引擎在滚动升级或混部时自动识别不兼容组合，再把这些校验纳入首笔传输前的握手。请求级的前缀来源另按 §5 处理 |
| 先实测组号，必要时修 | `_build_transfer_block_buckets` | 固定标签原版已经按层名跨 PP 匹配，但读取 `remote_block_ids` 时用的是 **D 的** `group_index`。P 的元数据实际已发布自己的 `group_indices`。首版可要求每个已匹配层的两侧组号一致并在不符时拒绝。要支持不同组序，源表索引用 `remote_metadata.group_indices[remote_layer_index]`，目的表用本地组号；把源、目的组及页倍率纳入块映射复用键和地址生成的分桶条件，以处理一个 D spec 对多个 P 组、同一请求在各组拥有不同块表的情况。单纯层名相同不足以证明块表一致 |
| 先实测页规格，必要时修 | runner、`_compute_group_block_ids`、`_append_spec_transfer_addresses` | 允许两个 manager block 所含内核页数不同，校验两端每内核页覆盖的 token 数一致。特别检查 TP4→TP2 下的局部前缀命中和最后一个不足整页的块。若有效载荷一致，只规划复制区间。若内层布局确有差异，可先统一 runtime 布局，再考虑相应组件的 pack/unpack。转换须用独立接收区，写完 D 目标并同步后才上报完成 |
| 典配的两条异常路径 | 代理、V2 scheduler、Ascend 重计算调度器 | D 继续启用 `recompute_scheduler_enable=true`。内存压力触发抢占时，基础连接器没有成功卸载状态的请求可返回 P 重算。另一路是远端读取失败，`kv_load_failure_policy` 默认 `fail`，平台对混合模型显式拒绝该项的 `recompute` 值。分别验证抢占续跑与远端失败上报，保留 `WAITING_FOR_REMOTE_KVS`、ACK 和延迟释放，并单独统计每次重算 |

以下为固定标签的分析。工作区的定向回归为不同组分配不同源块 ID，交换组序并构造不等深度的局部命中，校验各组实际读出的源页和目的页。目标拓扑上的实际组序须从两端启动清单确认。[握手字段][meta] · [当前块表索引与内核页检查][groupmap] · [vLLM 接收完成处理][ready]

例如在上述 MTP=3、每 rank 一个 KV head、SSM 和 conv 均为 BF16 的条件下，每个 token 的主 K+V 占 1024 字节。仅按完整 GDN 状态大小向上对齐到 128 token，TP4 的最低页容量为 512 token，TP2 为 896 token。这个例子解释了为什么不能要求两侧一个 manager block 一一对应。联调中应读取最终生效的 manager/kernel 页倍率，在冷、热请求上分别核对按 token 区间展开后的内核页覆盖。当前代码部分分支会按两端块数的较小值截取，需验证截去的确实只是分配余量。[vLLM 混合页对齐][alignment] · [V2 块 ID 展开][pull]

### 热命中时，D 究竟需要拉什么

§5.2 的 D 使用 Ascend 的异步重计算调度器。它先查本副本的分组命中，再把按调度块向下对齐的本地长度交给 V2。对 N>1 的请求，V2 返回的候选外部 token 数是 `max(N−1−传入的本地长度, 0)`。若本地已有部分块，只有远端越过本地有效尾部，调度器才舍弃该尾部并采用远端后缀。最终有外部 token 时，V2 同时传递 D 各组未哈希块表和完整块表，安排异步读。最终为零且 P 传输参数齐备时，D 可以直接 ACK。相同输入再次到达，尤其换了 D 副本时，实际执行哪条路径取决于本次可恢复的状态。[D 的实际调度分支][d-hit] · [V2 拉取与直接 ACK][d-load]

1. **固定标签中，某个组的命中比其他组深。** 连接器支持查询分组命中。符合混合缓存条件时，vLLM 可先以 full-attention 命中作为候选。若最终外部 token 为零而各组命中分歧，D 会重新取各组可共同恢复的边界。若该边界回退至 N−1 之前，这段代码没有再次向 V2 请求缺口，后续有可能由 MXFP 的 D 本地计算该段。应制造组间不等命中并记录最终起点。若目标拓扑触发，就在回退后重算外部区间，按各组缺口补拉或恢复至约定位置，使 INT→MXFP 切换点可复现。[混合组命中规则][hybrid-hit] · [D 的回退分支][d-hit]
2. **注意力页与私有状态的恢复方式不同。** 固定标签中，无上下文并行时，V2 对 full-attention 家族按请求级 `num_computed_tokens` 跳过源内核页，对目的端则使用各组的未哈希块表。核对 target、draft、compressed 各自第一个缺页的逻辑 token 位置，尤其在 verifier 尾块被保留或淘汰时。若不同组起点不一致，就按“逻辑层、源/目的组、token 区间”配对各页，检查有效区间覆盖。Mamba 取 P 的已提交快照，写入 D 跳过 speculative 预留块的提交槽。raw ring 随当前请求整环拉取。走直接 ACK 时，必须由共同恢复点和必要的本地重放保证新请求有足够的 raw 历史。Ascend 协调器已将私有 tail 的压缩比计入命中对齐，且只在特定角色和缓存组应用 verifier 尾块裁剪。用真实余数验证本地恢复与整环导入两条路径。[源/目的页与提交槽][block-pair] · [私有 tail 对齐][tail-align] · [P/D 分组裁剪][group-hit]

用改动前的 D 调度分支和 V2 匹配函数做了一个主机侧实验。固定 N=1793、模拟调度块长 896，向分组查询注入下面的命中结果。最后一行验证了上述回退后外部缺口未重算的控制流。组命中由实验注入，实际 NPU 上能否产生同样的组分歧还要采样确认。[D 调度实现][d-hit] · [V2 匹配函数][d-load]

| 注入的 D 本地命中 | 最终本地 token | 最终外部 token | 发起异步拉取 |
|---|---:|---:|---|
| 冷，命中 0 | 0 | 1792 | 是 |
| 候选 896，组间有分歧 | 896 | 896 | 是 |
| 共同可恢复至 1792 | 1792 | 0 | 否 |
| 候选 1792，重新协调后只可恢复至 896（原版） | 896 | 0 | 否，896 个 token 的缺口落到 D 的后续计算 |
| 相同注入条件（工作区修正版） | 896 | 896 | 是，从 P 补齐至 1792 |

### MTP、异步调度与 Decode 图的交接

P 的 draft 层在最后一个 PP 阶段。导出时，attention 组按 prompt 长度截取，Mamba 组剔除 speculative 尾块，raw 组保留整环。MRV2 在非末 PP 阶段处理延迟返回的采样结果前会恢复对应 batch 的块表行，然后按实际接受数对齐 Mamba 状态。D 的 QSA 区分 prefill 和可捕获的 decode 形状，draft 的 QKV/RoPE 投影也已有独立的图回放路径。应直接复用这些代码，逐请求核对 P 导出的位置、D 的 block table 和写槽，以及同一组已提交 token 在拒绝和再次提议后得到的下一步 logits。若只在并发或图回放时出错，按请求追踪最后一次写入、传输完成事件、首次 target/draft 读取和 ACK 顺序，定位到对应缓冲区或依赖。[P 导出规则][sched-base] · [PP 延迟采样对齐][pp-accepted] · [Decode 图元数据][qsa-graph] · [draft 图投影][draft-graph]

## 4. 跨代网络与数据量

910B 主机承担 TP/PP 通信，950DT 每个 D 副本在本机进行 TP 通信。两机之间由 950DT 上的 Mooncake Transfer Engine 读取 910B 已注册的设备缓存。V2 的 TE 以 `P2PHANDSHAKE`、`ascend` 初始化。950DT 同机配方默认使用 UB/UBC 超节点平面。若沿用前期的 D 侧 400G Host 网卡，需按实际服务器、驱动、CANN/HIXL 和 Mooncake 版本确认双方共同支持的传输面。950DT Host RoCE 按物理 NPU ID 配置 endpoint 文件，通过 `ascend_local_comm_res_path` 加载。910B 的 Host/Device 网卡选择和设备缓存可读性应通过跨机读回校验。[多节点通信指南][net] · [物理 NPU 的 endpoint 选择][endpoint] · [TE 初始化及内存注册][te]

先在同一对真实节点用实际 DP/TP 可见设备、同一 TE 构建方式，做 D 拉 P 的已注册缓冲读回，校验逐字节内容、方向、超时与并发。再用模型实际的 64 KiB 主 KV 单页、8 KiB compressed 页和 GDN 分散区间测有效带宽与 p95/p99。若该硬件组合无法设备直读，备选实现是 P 将有效区间聚合到有界的 pinned Host 缓冲，经共同支持的 Host 网络发到 D，再由 D 拷入目标页。桥接路径要计入 D2H/H2D、暂存内存、背压、请求取消和完成事件，这属于新增传输实现。

以冷交接 **8192 个已计算 token**、12 个主 QSA 层、一个 TP2 的 D rank 为例，主 K/V 有效载荷为 96 MiB，压缩 key 为 6 MiB，36 层 BF16 GDN 在 MTP=3 配置下的一份当前状态另约 29.1 MiB。另计 raw ring、PLE、MTP 层、按页取整以及另一个 D rank 的流量。这里估的是组件有效字节；实测时可同 TE 日志里的 bytes、ranges、耗时逐项核对。即使单次数据量相近，GDN 的 TP4→TP2 也可能因小区间更多而增加交接时延。[页形状][slab] · [TE 传输统计][pull]

热请求按组统计实际传输量。主 KV 和 compressed 计缺失的内核页，当前请求需要远端装载时再计完整 ring、已提交的 GDN/PLE 快照以及 draft 组件。P 的命中率衡量省下的 Prefill 计算，D 的命中和每组缺页才决定跨机传输量。两个数字应分开报告。[V2 实际读页][pull] · [D 的外部匹配][d-load]

## 5. 混合权重精度与前缀复用

同一前缀在 P 上经过整数投影和 MoE 得到的历史，在 D 原生 MXFP 模型上重新计算会有不同的数值。差异会进入 QSA 的 K/V、稀疏索引选择和后续 GDN 递归状态；即便 GDN 层的权重都标为 `FLOAT`，它们收到的上游激活也可能不同。D 的首个 logits 就是“INT 历史 + MXFP 末 token 前向”的结果。逐字节传对状态可以排除搬运错误，不能推出异构输出等价于全程 950DT。单端模型卡成绩也不能用来估算混合链路损失。[权重覆盖与模型卡评测](qwen38-w4a8-comparison.md)

**热前缀的验收语义是，同一输入在同一权重组合、同一交接位置下，命中前后应得到可复现的结果。** P 可以复用自己的 INT 前缀。D 中相同的 token 序列可能是先前从 P 导入的 INT 历史，也可能包含 D 用 MXFP 续算的后缀。例如第一轮在第 k 个 token 后切换到 D，下一轮把生成结果并入更长的 prompt，按典配应由 P 计算到新的 N−1。两轮在 k 之前可以共享，k 之后的旧 D 历史则需要与新 P 历史区分。仅固定两套权重的 revision 无法区分这两种来源。vLLM 的前缀哈希包含父哈希、token IDs 和请求附加身份，固定标签的原始键没有记录这次 P→D 的切换位置。[前缀哈希][hash] · [D 接收后缓存发布][ready]

**适配方案。** vLLM 把已生成 token 加入 `all_token_ids` 并更新块哈希。正常计算后的缓存提交上限取已确定的请求 token 数，可超过原 prompt 长度。D 因此需要在可共享块的发布和查找处区分从 P 导入的区间与 D 续算的区间。固定权重对可按实例记录权重身份，沿用 V2 的 P 已提交边界。边界前继续共享相同来源的块，边界后的派生键纳入来源变化和切换位置。对跨切换点的块，可复用同源的已提交部分，或回到上一个可恢复位置，再从 P 补齐受影响的区间。修正覆盖 target、draft 及相关状态组，并按每组实际可发布的范围生效。[已生成 token 的哈希][output-hash] · [缓存提交上限][cache-commit] · [前缀键][hash] · [P 发布、D 拉取][sched-pull]

抢占会再次改变这条来源链。§5.2 的代理收到 `stop_reason="recomputed"` 后，按已生成内容重组请求并重新选 P/D。固定标签的示例代码对 chat 拼入消息内容，对流式回复按 chunk 更新生成计数。应核对重试提交的精确 token IDs、已提交输出长度以及新的 P/D 切换点，包含多轮聊天和部分 draft 被拒绝的情况。若文本拼接或计数导致偏移，代理需保存已提交的 token 历史和剩余预算，重试复用正确的上下文并避免向客户端重复输出。这条路径和远端读取失败采用不同的处理策略。[D 抢占返回 P][preempt] · [代理重试][proxy-retry] · [混合模型的加载失败策略][failure-policy]

旧版报告的“P 命中多少”与“D 缺多少”仍要分别计算。对这个模型，主 KV 和 compressed 可按前缀增长，raw 环是请求私有状态，GDN/PLE 需要同一恢复位置的快照，MTP 还影响尾部。故单一 token 命中长度不足以恢复请求。§5.2 只需处理 HBM 中本地前缀和当前请求的 P→D 拉取。若后续扩展到 §5.5 的 Host/SSD 缓存池，还需将这些来源与布局信息持久化，并记录各组能从哪个位置重放。已有 AscendStore 的 Qwen 路径会为不可外存的 raw 状态选择可重放边界，这与 V2 直接传当前请求的完整 raw 环是两种不同的生命周期。[旧版增量 Prefill 分析](kv-cache-and-incremental-prefill.md) · [ring 的前缀属性][ring] · [本版池化与重放说明][pool]

## 6. 完整典配的验收矩阵

下表所有端到端用例使用 §1 的同一套启动参数。通过请求顺序、共同前缀长度、D 副本选择、batch 形状和并发压力构造差异。部署前的已知字节读回只验证传输通路。端到端验收需要在特性共同生效时取得下面的证据。

| 场景 | 如何构造 | 验收依据 |
|---|---|---|
| 端点与基线 | 从两端启动日志和实际 worker 导出拓扑、缓存 spec、draft owner 和生效参数。用 D 两个副本分别读取 P 两个 PP 阶段的已知字节 | revision、BF16、布局、分片、角色和特性符合 §1。两个 D 副本都具备访问完整源层集合的能力 |
| 首次输入、分块和页尾 | 用新的短输入和跨 8192 token 的长输入。覆盖 N=1/2，并令 N−1 落在 4、8、128 以及实际 manager/Mamba 块边界的前后。采集 P 发送前与 D 首次消费前的状态 | 有外部缺口时可见实际 TE 读取。按逻辑坐标比对 target/draft 主 KV、compressed、有效 raw 行及其 INT64 位置、GDN conv/SSM 和 PLE。再对照 D 首个输出及追加后的下一页 |
| 共同前缀，P/D 命中不对称 | 连续发“共同前缀＋不同后缀”，使 P 命中而所选 D 冷。预热 D 后再测两端均部分命中。通过调换副本及有控制的淘汰覆盖 P 命中更深、D 命中更深和组间命中分歧 | 同时记录 P 本地命中及实算量、所选 D 的本地命中与外部 token 数、各组实际 bytes/ranges。P 有增量计算收益，D 复用兼容页，其余有效区间和必要快照完整，热、冷两种执行得到一致的混合参考结果 |
| 重复完整输入与多轮复用 | 同一输入原样重复，分别命中同一 D 副本和调度至另一副本。再把上一轮生成文本加入下一轮输入，让旧的权重切换点落在页中。在相应边界制造已可完全本地恢复及仍需补拉的情形 | 相同 prompt 仍要计算末 token。按实际共同恢复点解释直接 ACK、补拉或边界重放。跨轮保留同源共享页，重建来源发生变化的后缀。两副本的首个及后续 logits 相符 |
| MTP 接受、拒绝与异步图回放 | 在有外部拉取和有本地复用的请求上分别连续生成，覆盖 0、部分和 3 个 draft 被接受。交错多个请求的收包、结束和重新分配，挑选可捕获的 decode 形状 | 查看实际 draft、accepted、每个提议位置接受数及每步输出。记录 D target/draft 的图捕获与实际回放，检查拒绝后的有效位置、GDN/PLE 提交槽与 ring 下一次读取。逐步 logits 与相同已提交历史的参考一致 |
| 压力重算、取消与链路失败 | 在 D 容量压力下触发抢占回 P，覆盖流式和非流式。另在并发交接时中止一个请求、注入远端读取失败 | 重算请求从准确的 token 位置续跑，输出无跳过或重复。失败请求不发布残缺块，其余请求仍可复用正确页。记录各 D worker 接收完成、P 释放或超时回收的顺序 |
| 精度、性能与容量 | 对同一份 P 历史按目标坐标独立组装参考状态，让同一个 D 在固定后续 token 上计算 logits。另与各自同构典配比较业务精度和相同负载下的性能，按冷、热、长 prompt 及并发分桶 | 同源在线与参考之差在同后端重复运行波动内。按业务语料覆盖短长输入、中文、代码和图文场景。分别报告相对两个同构基线的 top-k、logprob/NLL 和任务分数，以及 TTFT、TPOT、吞吐、p95/p99、Host/HBM 峰值、MTP 接受率（接受数/实际草拟数）和跨机字节，按业务预算判定 |

**可行性判定。** 源码与主机侧地址核算已支持直接开展完整典配验证。部署需要统一 SSM dtype、修正混合拓扑声明，并核对实际分组。对于热命中，优先验证来源切换、组间命中分歧和 D 的直接 ACK。对于 MTP，优先验证最后一个 P 阶段的 draft 状态、D 的拒绝回退和实际图回放。分组映射和热命中补拉已经按首节改动并完成本地回归。跨代设备直读仍须真机验证。当前尚无该硬件组合的端到端运行、质量或性能数据。

[tutorial]: https://docs.vllm.ai/projects/ascend/zh-cn/v0.32.0rc/tutorials/models/Qwen3.8-Flash-Next.html#52-pd
[tagdoc]: https://github.com/vllm-project/vllm-ascend/blob/24487f4f48ee99cf45d86d1c504e645549b8c1ef/docs/source/tutorials/models/Qwen3.8-Flash-Next.md#52-basic-pd-separation-deployment
[modelslim]: https://github.com/vllm-project/vllm-ascend/blob/24487f4f48ee99cf45d86d1c504e645549b8c1ef/vllm_ascend/quantization/configs/modelslim_config.py#L786
[ssmconfig]: https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/model_executor/models/config.py#L853-L878
[modelconfig]: https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/model_executor/models/config.py#L910-L918
[qsa]: https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/models/qwen4_exp/amd/qsa.py#L183-L218
[state]: https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/models/qwen4_exp/amd/model.py#L662-L723
[raw]: https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/models/qwen4_exp/common/qsa_cache.py#L811-L878
[ring]: https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/kv_cache_interface.py#L909-L942
[slab]: https://github.com/vllm-project/vllm-ascend/blob/24487f4f48ee99cf45d86d1c504e645549b8c1ef/vllm_ascend/models/qwen4_exp/cache_config.py#L239-L300
[views]: https://github.com/vllm-project/vllm-ascend/blob/24487f4f48ee99cf45d86d1c504e645549b8c1ef/vllm_ascend/worker/v2/attn_utils.py#L1751-L1848
[idx]: https://github.com/vllm-project/vllm-ascend/blob/24487f4f48ee99cf45d86d1c504e645549b8c1ef/vllm_ascend/models/qwen4_exp/qsa.py#L312-L351
[gdn]: https://github.com/vllm-project/vllm-ascend/blob/24487f4f48ee99cf45d86d1c504e645549b8c1ef/vllm_ascend/ops/gdn.py#L844-L924
[mtp]: https://github.com/vllm-project/vllm-ascend/blob/24487f4f48ee99cf45d86d1c504e645549b8c1ef/vllm_ascend/models/qwen4_exp/mtp.py#L75-L166
[proxy]: https://github.com/vllm-project/vllm-ascend/blob/24487f4f48ee99cf45d86d1c504e645549b8c1ef/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py#L855-L1019
[registry]: https://github.com/vllm-project/vllm-ascend/blob/24487f4f48ee99cf45d86d1c504e645549b8c1ef/vllm_ascend/distributed/kv_transfer/__init__.py#L91-L96
[sched-base]: https://github.com/vllm-project/vllm-ascend/blob/24487f4f48ee99cf45d86d1c504e645549b8c1ef/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/base_scheduler.py#L127-L225
[sched-pull]: https://github.com/vllm-project/vllm-ascend/blob/24487f4f48ee99cf45d86d1c504e645549b8c1ef/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/pull_scheduler.py
[meta]: https://github.com/vllm-project/vllm-ascend/blob/24487f4f48ee99cf45d86d1c504e645549b8c1ef/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/metadata.py#L17-L38
[register]: https://github.com/vllm-project/vllm-ascend/blob/24487f4f48ee99cf45d86d1c504e645549b8c1ef/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/base_worker.py#L262-L414
[pull]: https://github.com/vllm-project/vllm-ascend/blob/24487f4f48ee99cf45d86d1c504e645549b8c1ef/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/pull_worker.py
[gdnmap]: https://github.com/vllm-project/vllm-ascend/blob/24487f4f48ee99cf45d86d1c504e645549b8c1ef/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/pull_worker.py#L923-L1116
[groupmap]: https://github.com/vllm-project/vllm-ascend/blob/24487f4f48ee99cf45d86d1c504e645549b8c1ef/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/pull_worker.py#L649-L699
[ready]: https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/core/sched/scheduler.py#L3128-L3187
[tests]: https://github.com/vllm-project/vllm-ascend/blob/24487f4f48ee99cf45d86d1c504e645549b8c1ef/tests/ut/kv_offload/mooncake_v2/test_pull_worker.py#L1479
[alignment]: https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/platforms/interface.py#L1037-L1105
[net]: https://github.com/vllm-project/vllm-ascend/blob/24487f4f48ee99cf45d86d1c504e645549b8c1ef/docs/source/tutorials/features/pd_disaggregation_mooncake_multi_node.md#atlas-850850e950-superpod-communication-configuration
[endpoint]: https://github.com/vllm-project/vllm-ascend/blob/24487f4f48ee99cf45d86d1c504e645549b8c1ef/vllm_ascend/utils.py#L688-L720
[te]: https://github.com/vllm-project/vllm-ascend/blob/24487f4f48ee99cf45d86d1c504e645549b8c1ef/vllm_ascend/distributed/kv_transfer/utils/mooncake_transfer_engine.py#L13-L58
[hash]: https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/core/kv_cache_utils.py#L625-L724
[pool]: https://github.com/vllm-project/vllm-ascend/blob/24487f4f48ee99cf45d86d1c504e645549b8c1ef/docs/qwen38_mooncake_basic_pooling.md
[hybrid-hit]: https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/core/kv_cache_manager.py#L323-L369
[d-hit]: https://github.com/vllm-project/vllm-ascend/blob/24487f4f48ee99cf45d86d1c504e645549b8c1ef/vllm_ascend/core/recompute_scheduler.py#L547-L617
[d-load]: https://github.com/vllm-project/vllm-ascend/blob/24487f4f48ee99cf45d86d1c504e645549b8c1ef/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/pull_scheduler.py#L580-L653
[block-pair]: https://github.com/vllm-project/vllm-ascend/blob/24487f4f48ee99cf45d86d1c504e645549b8c1ef/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/pull_worker.py#L754-L919
[tail-align]: https://github.com/vllm-project/vllm-ascend/blob/24487f4f48ee99cf45d86d1c504e645549b8c1ef/vllm_ascend/patch/platform/patch_kv_cache_coordinator.py#L238-L289
[group-hit]: https://github.com/vllm-project/vllm-ascend/blob/24487f4f48ee99cf45d86d1c504e645549b8c1ef/vllm_ascend/patch/platform/patch_kv_cache_coordinator.py#L473-L500
[pp-accepted]: https://github.com/vllm-project/vllm-ascend/blob/24487f4f48ee99cf45d86d1c504e645549b8c1ef/vllm_ascend/worker/v2/model_runner.py#L1417-L1453
[qsa-graph]: https://github.com/vllm-project/vllm-ascend/blob/24487f4f48ee99cf45d86d1c504e645549b8c1ef/vllm_ascend/models/qwen4_exp/qsa.py#L466-L505
[draft-graph]: https://github.com/vllm-project/vllm-ascend/blob/24487f4f48ee99cf45d86d1c504e645549b8c1ef/vllm_ascend/models/qwen4_exp/qsa.py#L597-L613
[preempt]: https://github.com/vllm-project/vllm-ascend/blob/24487f4f48ee99cf45d86d1c504e645549b8c1ef/vllm_ascend/core/recompute_scheduler.py#L123-L198
[proxy-retry]: https://github.com/vllm-project/vllm-ascend/blob/24487f4f48ee99cf45d86d1c504e645549b8c1ef/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py#L1199-L1248
[failure-policy]: https://github.com/vllm-project/vllm-ascend/blob/24487f4f48ee99cf45d86d1c504e645549b8c1ef/vllm_ascend/platform.py#L1274-L1280
[sp-ascend]: https://github.com/vllm-project/vllm-ascend/blob/24487f4f48ee99cf45d86d1c504e645549b8c1ef/vllm_ascend/patch/platform/patch_parallel_config.py#L7-L28
[shared-moe]: https://github.com/vllm-project/vllm-ascend/blob/24487f4f48ee99cf45d86d1c504e645549b8c1ef/vllm_ascend/ops/fused_moe/shared_experts.py#L124-L146
[graph-sizes]: https://github.com/vllm-project/vllm-ascend/blob/24487f4f48ee99cf45d86d1c504e645549b8c1ef/vllm_ascend/platform.py#L1403-L1425
[a2-policy]: https://github.com/vllm-project/vllm-ascend/blob/24487f4f48ee99cf45d86d1c504e645549b8c1ef/vllm_ascend/device/hardware_profile.py#L296-L307
[mc2-choice]: https://github.com/vllm-project/vllm-ascend/blob/24487f4f48ee99cf45d86d1c504e645549b8c1ef/vllm_ascend/ascend_forward_context.py#L258-L330
[moe-flags]: https://github.com/vllm-project/vllm-ascend/blob/24487f4f48ee99cf45d86d1c504e645549b8c1ef/vllm_ascend/ascend_config.py#L801-L816
[ple-share]: https://github.com/vllm-project/vllm-ascend/blob/24487f4f48ee99cf45d86d1c504e645549b8c1ef/vllm_ascend/models/qwen4_exp/ple_embedding.py#L20-L69
[cpu-bind]: https://github.com/vllm-project/vllm-ascend/blob/24487f4f48ee99cf45d86d1c504e645549b8c1ef/vllm_ascend/worker/worker.py#L1071-L1084
[kernel-flags]: https://github.com/vllm-project/vllm-ascend/blob/24487f4f48ee99cf45d86d1c504e645549b8c1ef/vllm_ascend/ascend_config.py#L128-L168
[mlapo-config]: https://github.com/vllm-project/vllm-ascend/blob/24487f4f48ee99cf45d86d1c504e645549b8c1ef/docs/source/user_guide/configuration/additional_config.md#L70-L78
[output-hash]: https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/request.py#L272-L298
[cache-commit]: https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/core/kv_cache_manager.py#L602-L618
