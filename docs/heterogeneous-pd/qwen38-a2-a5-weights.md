# Qwen3.8-Flash-Next A2 A5 权重分析

| 项目 | 内容 |
| --- | --- |
| 分析日期 | 2026-11-24 |
| 分析对象 | vLLM-Ascend 官方教程（中文版 v0.32.0rc，开发者预览版）§3.1 列出的两份 W4A8 权重 |
| 对照的源码版本 | vLLM-Ascend `releases/v0.32.0rc` |
| 证据口径 | 标“已核实”的内容直接读自官方教程、权重仓库文件或 vLLM-Ascend 源码；其余会标明是推断 |

## 1. 结论

两份权重是同一个基座模型的两种量化编码，分别对应两代芯片，不是精度档位的高低之分。

- **A2/A3 那份（`Qwen3.8-Flash-Next-w4a8`）是整数方案。** 路由专家用 INT4 权重，按输出通道缩放；注意力投影用 INT8；激活值在运行时动态量化成 INT8。
- **A5 那份（`Qwen3.8-Flash-Next-w4a8-mxfp`）是微缩放浮点方案。** 路由专家用 MXFP4（E2M1）权重，注意力投影用 MXFP8（E4M3），每 32 个输入元素共享一个 E8M0 缩放；激活值动态量化成 MXFP8。
- **量化的层范围相同。** 48 层 × 512 个路由专家走 4-bit，12 个全注意力层的 5 个投影走 8-bit，其余保持浮点。唯一的范围差异在 MTP 头：INT 版把它的注意力投影量化成 INT8，MXFP 版整个保留浮点。
- **体积几乎相同。** 194.20 GB 对 193.24 GB，相差不到 1 GB。
- **为什么是两份。** 教程只为每份权重标注了各自的硬件；vLLM-Ascend v0.32.0rc 的硬件能力表里，MX 和 FP8 相关的能力项只登记在 A5 上。能否交叉加载，教程和已读源码都没有明确说明。

## 2. 硬件代号对照

| 代号 | 芯片 | 教程中的叫法 | 教程中的镜像 |
| --- | --- | --- | --- |
| A2 | Ascend 910B | Atlas A2系列产品 | `quay.io/ascend/vllm-ascend:v0.32.0rc1-a2` |
| A3 | Ascend 910C | A3系列产品 | `quay.io/ascend/vllm-ascend:v0.32.0rc1-a3` |
| A5 | Ascend 950 系列 | Ascend 950DT系列产品 | `quay.io/ascend/vllm-ascend:v0.32.0rc1-a5` |

代号与芯片的对应来自 vllm-ascend issue #13452 的表头（A2 (Ascend 910B) / A3 (Ascend 910C) / A5 (Ascend 950)）和 issue #7157 的标题（Ascend950PR / Ascend950DT (A5)）。教程只验证了 950DT；950PR 能否使用这份权重，教程没有说。

## 3. 两份权重的基本信息

| 项目 | `Qwen3.8-Flash-Next-w4a8` | `Qwen3.8-Flash-Next-w4a8-mxfp` |
| --- | --- | --- |
| ModelScope 仓库 | `Eco-Tech/Qwen3.8-Flash-Next-w4a8` | `Eco-Tech/Qwen3.8-Flash-Next-w4a8-mxfp` |
| 教程标注的硬件 | Atlas A2系列产品 / Atlas A3系列产品 | Ascend 950DT系列产品 |
| 说明页标注的量化格式 | INT W4A8 / W8A8 混合精度 | MXFP W4A8 / W8A8 混合精度 |
| 量化工具 | ModelSlim 26.1.0 | ModelSlim 26.1.0 |
| 说明页的精度测试机型 | Ascend 910，8 卡 | Atlas 850E（Ascend 950DT），4 卡，TP4、EP |
| 说明页的测试镜像 | `vllm-ascend:v0.32.0rc-a3-openeuler-cann9.2.1-20261102-r67` | `vllm-ascend:v0.32.0rc-a5-openeuler-cann9.2.1-20261102-r67` |
| `config.json` | 两份逐字节相同 | 同左 |
| `quant_model_description.json` 条目数 | 298,143 | 150,617 |
| `model_quant_type` | `W8A8_DYNAMIC` | `W4A8_MXFP` |
| `group_size` | 0 | 32 |
| 权重分片 | 48 个 safetensors 文件，共 298,138 个张量 | 48 个 safetensors 文件，共 150,612 个张量 |
| 总大小 | 194,196,793,592 字节（194.20 GB） | 193,236,243,704 字节（193.24 GB） |

`model_quant_type` 只是描述文件里的一个汇总字段。两份权重都是 4-bit 和 8-bit 混合，这个字段不代表整份权重的位宽。

## 4. 量化覆盖范围

模型结构（`config.json`，已核实）：48 层，每 4 层一个全注意力层（第 3、7、…、47 层，共 12 个），其余 36 层是 GDN 线性注意力；每层 512 个路由专家，每个 token 激活 10 个；`hidden_size` 2560，专家中间维 640；另有 1 层 MTP 头。

下表逐条比对了两份 `quant_model_description.json`（已核实）。`FLOAT` 表示未量化。

| 模块 | `w4a8`（A2/A3） | `w4a8-mxfp`（A5） |
| --- | --- | --- |
| 主模型路由专家的 `gate_proj`、`up_proj`、`down_proj`（48 × 512 × 3） | `W4A8_DYNAMIC` | `W4A8_MXFP` |
| 12 个全注意力层的 `q_proj`、`k_proj`、`v_proj`、`o_proj` 和 `indexer.index_qk_proj` | `W8A8_DYNAMIC` | `W8A8_MXFP8` |
| MTP 头的上述 5 个投影 | `W8A8_DYNAMIC` | `FLOAT` |
| 36 个 GDN 线性注意力层的投影、卷积和归一化 | `FLOAT` | `FLOAT` |
| 共享专家、路由 `mlp.gate`、`shared_expert_gate` | `FLOAT` | `FLOAT` |
| 超连接（hyper connection）的混合权重和归一化 | `FLOAT` | `FLOAT` |
| PLE：n-gram 嵌入表（128 个分片）及其卷积、投影 | `FLOAT` | `FLOAT` |
| MTP 头的路由专家（512 个）及其余权重 | `FLOAT` | `FLOAT` |
| `embed_tokens`、`lm_head` | `FLOAT` | `FLOAT` |
| 视觉编码器 | `FLOAT` | `FLOAT` |

两份描述文件里，主模型部分标为 `FLOAT` 的条目完全一致（各 1,470 条）。差异只出现在被量化的条目上，统计见附录。

## 5. 存储格式

以第 0 层第 0 个路由专家和第 3 层的 `q_proj` 为例（已核实，读自分片的 safetensors 文件头）。方括号内是形状。

| 张量 | `w4a8` | `w4a8-mxfp` |
| --- | --- | --- |
| `gate_proj.weight`、`up_proj.weight` | I8，[320, 2560] | U8，[640, 1280] |
| `gate_proj.weight_scale` | F32，[640, 1] | U8，[640, 80] |
| `gate_proj.weight_offset` | F32，[640, 1] | 不存在 |
| `gate_proj.scale_bias` | F32，[640, 1] | 不存在 |
| `down_proj.weight` | I8，[1280, 640] | U8，[2560, 320] |
| `down_proj.weight_scale` | F32，[2560, 1] | U8，[2560, 20] |
| `down_proj.weight_offset` | F32，[2560, 1] | 不存在 |
| `down_proj.scale_bias` | F32，[2560, 16] | 不存在 |
| 第 3 层 `q_proj.weight` | I8，[12288, 2560] | F8_E4M3，[12288, 2560] |
| 第 3 层 `q_proj.weight_scale` | F32，[12288, 1] | U8，[12288, 80] |
| 第 3 层 `q_proj.weight_offset` | F32，[12288, 1] | 不存在 |

- **专家权重的打包方向不同。** 两份都是每个字节装两个 4-bit 值，每个专家三个投影合计 819,200 字节。INT 版沿输出维打包，640 个输出通道装成 320 行；MXFP 版沿输入维打包，2560 个输入装成 1280 列。
- **缩放粒度不同。** INT 版每个输出通道一个 F32 缩放。MXFP 版每 32 个输入元素一个单字节缩放，2560 / 32 = 80，640 / 32 = 20。
- **字节的含义由 vLLM-Ascend 源码确认。** INT 版的权重按 `int8` 解释为两个 INT4，源码称为对称量化；MXFP 版按 `float4_e2m1fn_x2` 解释为两个 FP4 E2M1，缩放按 `float8_e8m0fnu` 解释。
- **`scale_bias` 只在 INT 版有。** 源码注释说它是整数分组矩阵乘使用的补偿偏置，用来抵消激活量化的偏移。`down_proj` 的输入维会被行并行的列切分分开，所以它的 `scale_bias` 存成 16 段部分和，加载时求和还原。

## 6. 体积构成

两份权重各 48 个分片的文件头全部读过，张量字节数的加总与各自索引文件里的 `total_size` 完全一致（已核实）。单位是字节。

| 类别 | `w4a8` | `w4a8-mxfp` | 差值（MXFP − INT） |
| --- | ---: | ---: | ---: |
| 路由专家权重（4-bit 打包） | 60,397,977,600 | 60,397,977,600 | 0 |
| 路由专家的缩放等附加张量 | 4,907,335,680 | 3,774,873,600 | −1,132,462,080 |
| 12 个全注意力层的量化投影权重 | 617,349,120 | 617,349,120 | 0 |
| 这些投影的缩放张量 | 1,585,152 | 19,292,160 | +17,707,008 |
| MTP 头的注意力投影及配套张量 | 51,580,928 | 205,786,112 | +154,205,184 |
| PLE n-gram 嵌入表 | 102,400,491,800 | 102,400,491,800 | 0 |
| 主模型其余未量化权重（F32） | 12,078,190,080 | 12,078,190,080 | 0 |
| MTP 头其余张量（F32） | 10,222,817,280 | 10,222,817,280 | 0 |
| `embed_tokens` 和 `lm_head` | 2,542,796,800 | 2,542,796,800 | 0 |
| 视觉编码器 | 897,862,112 | 897,862,112 | 0 |
| PLE 投影和超连接混合器 | 78,807,040 | 78,807,040 | 0 |
| 合计 | 194,196,793,592 | 193,236,243,704 | −960,549,888 |

按数据类型统计：

| 数据类型 | `w4a8` 张量数 | `w4a8` 字节（占比） | `w4a8-mxfp` 张量数 | `w4a8-mxfp` 字节（占比） |
| --- | ---: | ---: | ---: | ---: |
| BF16 | 472 | 105,919,957,472（54.5%） | 472 | 105,919,957,472（54.8%） |
| I8 | 73,793 | 61,066,772,480（31.4%） | 0 | 0 |
| U8 | 0 | 0 | 147,516 | 64,192,143,360（33.2%） |
| F32 | 223,870 | 27,210,063,360（14.0%） | 2,561 | 22,506,793,472（11.6%） |
| F8_E4M3 | 0 | 0 | 60 | 617,349,120（0.3%） |
| I64 | 3 | 280 | 3 | 280 |

从这两张表能读出四点：

- **4-bit 权重的字节数完全相同，字节数不同的只有三类张量**：专家的附加张量、注意力投影的缩放、MTP 头的注意力投影。其余约 189 GB 的张量在两份里数量和字节数都一样，其中约 128 GB 连数据类型也一样，约 61 GB 只是类型标签不同（I8 对 U8 或 F8_E4M3）。数值是否相同没有比较。
- **MXFP 版少掉的 0.96 GB 来自专家的附加张量。** INT 版每个专家带 FP32 的缩放、偏置和 `scale_bias`，共 199,680 字节；MXFP 版只带单字节的块缩放，共 153,600 字节。`down_proj` 的 16 段 `scale_bias` 一项就占 INT 版附加张量的 82.1%。MTP 头的注意力投影在 MXFP 版里没有量化，多出 0.15 GB，抵消了一部分。
- **过半字节是 PLE n-gram 嵌入表。** 这张表有 128 个分片，每个是 BF16 的 [2500012, 160]，合计约 512 亿参数、102.4 GB，两份权重都没有量化它。checkpoint 里它挂在第 1 层下，`config.json` 的 `ple_layer_ids` 是 `[2]`。教程的启动命令通过 `--engram-config` 开启了 `cpu_offload`；vLLM-Ascend 源码对 engram 的注释提到表查找（table lookups），卸载的对象应该就是这张表，这一点是推断。
- **真正 4-bit 的只有路由专家，约占 31%。** 24,576 个专家（48 层 × 512 个）约 1208 亿参数。未量化的权重也不都是同一种浮点：嵌入表、`embed_tokens`、`lm_head`、视觉编码器、PLE 投影和超连接混合器是 BF16，按层的其余权重和 MTP 头的张量是 F32。

## 7. 运行时实现

两份权重的启动命令都只写 `--quantization ascend`，没有切换格式的参数。原因在 `vllm_ascend/quantization/configs/modelslim_config.py`（已核实）：vLLM-Ascend 从模型目录读取 `quant_model_description.json`，按层名查量化类型，`FLOAT` 的层走不量化的实现，其余按类型从注册表里取对应的方案。

| 项目 | `W4A8_DYNAMIC`（INT） | `W4A8_MXFP`（MXFP） |
| --- | --- | --- |
| 实现文件 | `methods/w4a8/w4a8.py` | `methods/w4a8/w4a8_mxfp4.py` |
| 专家权重 | `torch.int8`，每个元素装两个 INT4 | `torch.uint8`，每个元素装两个 FP4 |
| 专家缩放 | FP32 `[out, 1]`，另带 `weight_offset` 和 `scale_bias` | `uint8` `[out, in / 32]` |
| 激活量化 | `npu_dynamic_quant`，输出 `torch.int8` | `npu_dynamic_mx_quant`，输出 `torch.float8_e4m3fn` |
| 矩阵乘 | `npu_grouped_matmul`，INT8 激活乘 INT4 权重 | `npu_grouped_matmul` 或 `npu_quant_matmul`，权重类型 `float4_e2m1fn_x2`，缩放类型 `float8_e8m0fnu` |
| `group_size` | 必须为 0，大于 0 会报错拒绝 | 默认 32 |
| 加载后处理 | 转置，按 `int32` 视图使用，必要时转 NZ 格式；`scale_bias` 的 16 段求和 | 权重转 NZ 格式并转置，缩放重排 |
| 并行约束 | 未开专家并行时 TP 不能超过 16，因为 `scale_bias` 只有 16 段 | 已读代码里没有同类约束 |

两个方案加载后都保持 4-bit，不会在显存里还原成 INT8 或 BF16。

8-bit 部分的实现文件我没有读，下面只依据 checkpoint 里的数据类型和形状：`W8A8_DYNAMIC` 的权重是 INT8，带 FP32 的缩放和偏置；`W8A8_MXFP8` 的权重是 FP8 E4M3，带每 32 个输入元素一个块缩放。它们的激活值格式是按同类 4-bit 方案类推的。

## 8. 部署配置与精度

以下均出自教程和 ModelScope 说明页（已核实）。两边的部署参数不一样，我判断原因在硬件本身（卡数、显存、静态内核开关），不是权重格式的要求；教程没有逐项解释这些差异。

### 8.1 单节点混部（教程 §5.1）

| 项目 | A2 / A3（`w4a8`） | 950DT（`w4a8-mxfp`） |
| --- | --- | --- |
| 镜像 | `quay.io/ascend/vllm-ascend:v0.32.0rc1-a2` 或 `-a3` | `quay.io/ascend/vllm-ascend:v0.32.0rc1-a5` |
| 并行 | TP8 × DP1，设备 0–7 | TP4 × DP1，设备 0–3 |
| `--max-model-len` | 131072 | 141312 |
| `--max-num-seqs` | 8 | 32 |
| `--max-num-batched-tokens` | 4096 | 4096 |
| `--gpu-memory-utilization` | 0.93 | 0.90 |
| `--mamba-cache-mode align` | 有 | 该示例没有 |
| `enable_static_kernel` | A2 为 `false`，A3 为 `true` | `true` |
| 服务端口 | 8088 | 8087 |
| `--served-model-name` | `qwen3.8-flash-next` | `qwen3.8-flash-next-950-dt` |

两边相同的参数：`--quantization ascend`、`--trust-remote-code`、`--enable-expert-parallel`、`--async-scheduling`、`--enable-prefix-caching`，MTP 推测解码（`qwen3_5_mtp`，3 个推测 token），engram 的 CPU 卸载（`cpu_offload` 为 `true`），`cudagraph_mode` 为 `FULL_DECODE_ONLY`，以及环境变量 `VLLM_USE_MODELSCOPE=True` 和 `VLLM_USE_V2_MODEL_RUNNER=1`。

### 8.2 PD 分离

教程要求 Prefill 和 Decode 两个角色加载同一份权重，所以不能让一端用 INT 版、另一端用 MXFP 版。各场景的三种硬件都有示例：

| 教程章节 | 场景 | A2（`w4a8`） | A3（`w4a8`） | 950DT（`w4a8-mxfp`） |
| --- | --- | --- | --- | --- |
| §5.1 | 单节点混部 | TP8 × DP1 | TP8 × DP1 | TP4 × DP1 |
| §5.2 | 基础 PD 分离 | Prefill TP4 × PP2，Decode TP2 × DP4，两台 8 卡主机 | Prefill TP2 × PP4，Decode TP2 × DP4，一台 16 卡主机 | Prefill、Decode 各 TP2 × DP2，一台 8 卡主机 |
| §5.3 | 图文 10K | Prefill TP4 × PP2，Decode TP2 × DP4，两台 8 卡主机 | Prefill TP4 × PP2，Decode TP2 × DP4，一台 16 卡主机 | Prefill TP2 × PP2，Decode TP2 × DP2，一台 8 卡主机 |
| §5.4 | 长上下文，YaRN 扩到约 1M | Prefill TP2 × PP4，Decode TP2 × DP4，两台 8 卡主机 | Prefill TP2 × PP4，Decode TP2 × DP4，一台 16 卡主机 | Prefill、Decode 各 TP4 × DP1，一台 8 卡主机 |
| §5.5 | MemCache 三级池化 | 沿用 §5.2 的配置 | Prefill TP2 × PP2 × DP2，Decode TP2 × DP4，一台 16 卡主机 | Prefill、Decode 各 TP2 × DP2，一台 8 卡主机 |

### 8.3 精度

| 来源 | 硬件 | 权重 | GPQA Diamond | 备注 |
| --- | --- | --- | --- | --- |
| 教程 §7.1 | A2 系列 | 未注明 | 90.4 | |
| 教程 §7.1 | A3 系列 | 未注明 | 90.91 | 教程注明数据来自 W8A8、TP8 × DP1 配置 |
| 教程 §7.1 | 950DT 系列 | 未注明 | 91.2 | |
| 说明页 | Ascend 910，8 卡 | `w4a8` | 90.91（180/198） | MTP=3，异步调度开启 |
| 说明页 | Atlas 850E（950DT），4 卡 | `w4a8-mxfp` | 91.41（181/198） | MTP、异步调度均关闭 |

两份说明页的测试设置相同：AIS Bench，0-shot CoT，输出上限 65,536 tokens，batch size 32，temperature 1.0、top_p 0.95、top_k 20。官方精度都是 91.7。

说明页的两次测试，硬件、MTP 和异步设置都不同，温度又是 1.0，差值只有 1 道题。这组数字只能说明两种格式都接近官方精度，不能用来判断哪种格式更准。

## 9. 为什么是两份

教程 §3.1 把硬件写成“硬件要求”，这是最直接的依据。更深一层的原因是两代芯片的低精度矩阵乘路径不同，证据有四条：

1. vllm-ascend issue #13452 给出的执行矩阵以 Kimi K3 的 MoE 路径为例：A2 和 A3 的 MoE 量化格式是 INT W4A8，即 INT4 权重乘 INT8 激活，SiTU 算子是 `DequantSituQuant`；A5 是 MXFP W4A8，即 MXFP4 权重乘 MXFP8 激活，算子是 `SituMxQuant`。
2. issue #7157 是 Ascend 950PR 和 950DT 的支持路线图，把 MXFP8 和 MXFP4 列为专门为 Ascend 950 补齐的量化能力。
3. 官方量化指南讲原生 FP8 检查点时写明：950PR 和 950DT 系列在加载时把缩放重组成 MXFP8，使用原生 FP8 矩阵乘；其他昇腾代际把缩放解析成模型的数据类型，由 BF16 矩阵乘执行。
4. vLLM-Ascend v0.32.0rc 的 `vllm_ascend/device/hardware_profile.py` 里，`CANN_MEGAMOE_MXFP`、`FP8_ATTENTION`、`DYNAMIC_MX_QUANT_FUSION`、`ENGRAM_MXFP8` 这些能力项只出现在 A5 的能力集里。A5 的设备适配器族是 `FP8_OPTIMIZED`，A2 和 A3 是 `STANDARD`。

第 4 条要留一点余地。该文件的注释说明，能力项描述的是软件和硬件栈里可用的代码路径，缺少某项不代表芯片上所有相关运算都不支持。所以能下的结论是 vLLM-Ascend 把 MX 路径当作 A5 专属能力来实现，不能进一步断言 A2 和 A3 的芯片在硬件层面不支持 MX。

## 10. 未验证事项

- **交叉加载。** A5 能否加载 INT 版、A2 和 A3 能否加载 MXFP 版，教程没有说。已读的三个量化实现文件里没有按硬件代际拦截 `W4A8_MXFP` 的显式检查；它依赖的算子在别的硬件上能否执行，没有验证。
- **张量数值。** 分析只读了描述文件、索引和 safetensors 文件头，没有下载权重数值。INT 版专家的 `weight_offset` 是否全为 0（源码的线性层实现这样要求），没有直接核对。
- **8-bit 方案的实现。** `W8A8_DYNAMIC` 和 `W8A8_MXFP8` 的实现文件没有读，第 7 节末尾关于激活值的说法是类推。
- **精度对比。** 第 8.3 节的数字不是受控实验。
- **量化配方。** 说明页只给了量化命令和 ModelSlim 版本，没有公开量化配置，比如哪些层选 4-bit、校准数据是什么。本分析看到的是量化的结果，不是过程。
- **芯片层的原因。** 没有查昇腾芯片手册，矩阵单元支持哪些数据类型不在本文的证据范围内。
- **engram 与 PLE 的对应。** 第 6 节说 `--engram-config` 卸载的是 PLE 嵌入表，这是推断。
- **950PR。** 教程和说明页只涉及 950DT。

## 11. 核对方法与复现

用到的数据在 2026-11-24 从 ModelScope 拉取：

| 文件 | `w4a8` | `w4a8-mxfp` | 用途 |
| --- | --- | --- | --- |
| `config.json` | 完整下载 | 完整下载 | 模型结构；两份逐字节比较 |
| `README.md` | 完整下载 | 完整下载 | 说明页的格式、机型、精度 |
| `quant_model_description.json` | 完整下载，26.8 MB | 完整下载，12.9 MB | 逐条统计量化类型，比较键集合 |
| `quant_model_weights.safetensors.index.json` | 完整下载，37.0 MB | 完整下载，18.5 MB | 张量总数、`total_size`、分片数 |
| 48 个 `.safetensors` 分片 | 只取文件头 | 只取文件头 | 数据类型、形状、字节数 |

ModelScope 的 `resolve/master/<文件>` 支持 HTTP Range 请求，所以不用下载权重就能读文件头。safetensors 格式的前 8 字节是小端 u64，表示文件头长度，随后是 JSON。下面的例子取第 1 个分片的文件头，列出第 0 层第 0 个专家的 `gate_proj`：

```python
import json
import struct
import urllib.request

BASE = 'https://www.modelscope.cn/models/Eco-Tech/{}/resolve/master/{}'

def get_range(url, rng):
    req = urllib.request.Request(url, headers={'Range': 'bytes=' + rng})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()

def header(repo, shard):
    name = 'quant_model_weights-%05d-of-00048.safetensors' % shard
    url = BASE.format(repo, name)
    (n,) = struct.unpack('<Q', get_range(url, '0-7'))
    return json.loads(get_range(url, '8-%d' % (8 + n - 1)))

h = header('Qwen3.8-Flash-Next-w4a8', 1)
for name, info in h.items():
    if 'layers.0.mlp.experts.0.gate_proj' in name:
        print(name, info['dtype'], info['shape'])
```

对两份权重各 48 个分片重复这一步，把每个张量的 `data_offsets` 首尾之差累加，就得到第 6 节的字节数。文件头是外部数据，脚本用 `python3 -I` 运行，只把它当 JSON 解析。

源码读的是 vLLM-Ascend 仓库 `releases/v0.32.0rc` 分支上的四个文件：`vllm_ascend/quantization/configs/modelslim_config.py`、`vllm_ascend/quantization/methods/w4a8/w4a8.py`、`vllm_ascend/quantization/methods/w4a8/w4a8_mxfp4.py`、`vllm_ascend/device/hardware_profile.py`。

## 12. 参考来源

- [vLLM-Ascend 教程：Qwen3.8-Flash-Next（中文版 v0.32.0rc）](https://docs.vllm.ai/projects/ascend/zh-cn/v0.32.0rc/tutorials/models/Qwen3.8-Flash-Next.html)
- [vLLM-Ascend 量化指南（中文版 v0.32.0rc）](https://docs.vllm.ai/projects/ascend/zh-cn/v0.32.0rc/user_guide/feature_guide/quantization.html)
- [Eco-Tech/Qwen3.8-Flash-Next-w4a8（ModelScope）](https://www.modelscope.cn/models/Eco-Tech/Qwen3.8-Flash-Next-w4a8)
- [Eco-Tech/Qwen3.8-Flash-Next-w4a8-mxfp（ModelScope）](https://www.modelscope.cn/models/Eco-Tech/Qwen3.8-Flash-Next-w4a8-mxfp)
- [modelslim_config.py（releases/v0.32.0rc）](https://github.com/vllm-project/vllm-ascend/blob/releases/v0.32.0rc/vllm_ascend/quantization/configs/modelslim_config.py)
- [w4a8.py（releases/v0.32.0rc）](https://github.com/vllm-project/vllm-ascend/blob/releases/v0.32.0rc/vllm_ascend/quantization/methods/w4a8/w4a8.py)
- [w4a8_mxfp4.py（releases/v0.32.0rc）](https://github.com/vllm-project/vllm-ascend/blob/releases/v0.32.0rc/vllm_ascend/quantization/methods/w4a8/w4a8_mxfp4.py)
- [hardware_profile.py（releases/v0.32.0rc）](https://github.com/vllm-project/vllm-ascend/blob/releases/v0.32.0rc/vllm_ascend/device/hardware_profile.py)
- [vllm-ascend issue #13452](https://github.com/vllm-project/vllm-ascend/issues/13452)
- [vllm-ascend issue #7157](https://github.com/vllm-project/vllm-ascend/issues/7157)

## 附录：量化描述文件统计

| 量化类型 | `w4a8` 条目数 | `w4a8-mxfp` 条目数 | 对应的张量 |
| --- | ---: | ---: | --- |
| `W4A8_DYNAMIC` | 294,912 | 0 | 路由专家的 `weight`、`weight_scale`、`weight_offset`、`scale_bias`（73,728 × 4） |
| `W4A8_MXFP` | 0 | 147,457 | 路由专家的 `weight` 和 `weight_scale`（73,728 × 2），外加 `model_quant_type` 字段 |
| `W8A8_DYNAMIC` | 196 | 0 | 主模型 12 × 5 个投影各 3 个张量（180），MTP 头 5 个投影各 3 个张量（15），外加 `model_quant_type` 字段 |
| `W8A8_MXFP8` | 0 | 120 | 主模型 12 × 5 个投影各 2 个张量 |
| `FLOAT` | 3,031 | 3,036 | 未量化的张量 |
| 其他 | 4 | 4 | `version`、`group_size`、`metadata`、`optional` |
| 合计 | 298,143 | 150,617 | |

两份描述文件的差异：

- 只在 INT 版出现的键 147,526 个：专家的 `weight_offset` 和 `scale_bias`（147,456 个），主模型注意力投影的 `weight_offset`（60 个），MTP 头注意力投影的 `weight_scale` 和 `weight_offset`（10 个）。
- 只在 MXFP 版出现的键 0 个。
- 同名但类型不同的键 147,583 个：路由专家的 `weight` 和 `weight_scale`（147,456 个），主模型注意力投影的 `weight` 和 `weight_scale`（120 个），MTP 头注意力投影的 `weight`（5 个，INT 版 `W8A8_DYNAMIC`，MXFP 版 `FLOAT`），以及 `model_quant_type` 和 `group_size` 两个字段。
- 完全相同的键 3,034 个：3,031 个 `FLOAT` 条目，加 `version`、`metadata`、`optional`。
