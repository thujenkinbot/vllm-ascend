# Qwen3.8-Flash-Next 在 Atlas A2/A3 和 Ascend 950DT 上的 W4A8 权重分析

vLLM-Ascend `v0.32.0rc` 教程为 Atlas A2/A3 列出整数 W4A8 checkpoint，为 Ascend 950DT（A5）列出微缩放浮点 W4A8 checkpoint。主模型的 MoE 路由专家分别用 **INT4 × INT8** 和 **MXFP4 × MXFP8**，主模型中采用低精度的投影范围相同。MTP 预测层另有一处差异，A2/A3 版量化 5 个注意力投影，950DT 版的 MTP 权重保留浮点。[官方教程 §3.1][weights] · [A2/A3 量化清单][int-quant] · [950DT 量化清单][mx-quant]

## Checkpoint 和硬件范围

| 项目 | Atlas A2/A3 | Ascend 950DT（A5） |
| --- | --- | --- |
| ModelScope ID | `Eco-Tech/Qwen3.8-Flash-Next-w4a8` | `Eco-Tech/Qwen3.8-Flash-Next-w4a8-mxfp` |
| 模型卡量化格式 | INT W4A8 / W8A8 混合精度 | MXFP W4A8 / W8A8 混合精度 |
| 教程镜像标签 | `v0.32.0rc1-a2` 或 `v0.32.0rc1-a3` | `v0.32.0rc1-a5` |
| 量化清单的 `model_quant_type` | `W8A8_DYNAMIC` | `W4A8_MXFP` |
| 量化清单的 `group_size` | 0 | 32 |
| Safetensors 分片 / 索引张量数 | 48 / 298,138 | 48 / 150,612 |

两份权重均由 ModelSlim 26.1.0 从 `Qwen/Qwen3.8-Flash-Next` 基座量化，发布的 `config.json` 逐字节相同。`model_quant_type` 是清单的汇总字段，具体层的格式以各张量的标记为准。INT 版索引中的张量更多，主要来自专家投影额外保存的 `weight_offset` 和 `scale_bias`。[A2/A3 模型卡][int-card] · [950DT 模型卡][mx-card] · [A2/A3 配置][int-config] · [950DT 配置][mx-config]

教程的 A5 示例使用 950DT，模型卡在 Atlas 850E 上测得结果。Ascend 950 系列还包括 950PR，这份 checkpoint 在 950PR 上的适用性需单独验证。[官方教程硬件与镜像说明][tutorial] · [Ascend 950 支持路线图][a5-roadmap]

## 量化格式和覆盖范围

语言主模型有 48 层，按 3 层 GDN 线性注意力、1 层 QSA 注意力重复排列。每层有 512 个路由专家，每个 token 激活其中 10 个。隐藏维度为 2560，单个专家的中间维度为 640。以下格式以 checkpoint 的张量量化清单为准。[A2/A3 配置][int-config] · [950DT 配置][mx-config]

| 项目 | Atlas A2/A3 | Ascend 950DT（A5） |
| --- | --- | --- |
| 路由专家的 `gate_proj`、`up_proj`、`down_proj`，共 73,728 个投影 | `W4A8_DYNAMIC`，INT4 权重 × 动态 INT8 激活 | `W4A8_MXFP`，FP4 E2M1 权重 × 动态 FP8 E4M3 激活 |
| 路由专家缩放粒度 | 权重按输出通道缩放，激活按 token 动态缩放 | 权重和激活沿矩阵乘的归约维度，每 32 个值共享一个 E8M0 scale |
| 12 个 QSA 层的 Q/K/V/O 投影和索引器 `index_qk_proj`，共 60 个投影 | `W8A8_DYNAMIC`，INT8 权重 × 动态 INT8 激活 | `W8A8_MXFP8`，FP8 E4M3 权重 × 动态 FP8 E4M3 激活 |
| 36 个 GDN 层的投影、卷积和归一化 | `FLOAT` | `FLOAT` |
| 共享专家、路由器、超连接、PLE n-gram 嵌入表、词嵌入、输出头和视觉编码器 | `FLOAT` | `FLOAT` |

`W4A8` 表示低精度矩阵乘的权重为 4 位、激活为 8 位。`FLOAT` 表示量化清单把该张量标为未量化，实际保存的浮点类型可从 safetensors 分片头区分，例如 PLE 嵌入表为 BF16，950DT 版 MTP 注意力投影为 FP32。[A2/A3 量化清单][int-quant] · [950DT 量化清单][mx-quant] · [INT4 实现][int4-code] · [MXFP4 实现][mx4-code]

## MTP 预测层

两版都配置了 1 个原生 MTP 预测层。主模型的路由专家使用 4-bit 权重，MTP 的 512 个路由专家则在两份清单中都标为 `FLOAT`。量化差异集中在 `mtp.layers.0.self_attn` 的 5 个投影。[A2/A3 配置][int-config] · [950DT 配置][mx-config] · [A2/A3 量化清单][int-quant] · [950DT 量化清单][mx-quant]

| MTP 组件 | Atlas A2/A3 | Ascend 950DT（A5） |
| --- | --- | --- |
| 注意力的 `q_proj`、`k_proj`、`v_proj`、`o_proj` 和索引器 `index_qk_proj` | `W8A8_DYNAMIC`，磁盘权重为 INT8，每个投影另带 FP32 的 `weight_scale` 和 `weight_offset` | `FLOAT`，磁盘权重为 FP32 |
| 512 个 MoE 路由专家、共享专家及其余权重 | `FLOAT` | `FLOAT` |

两份 checkpoint 各自完整的 MTP 注意力张量都位于第 19 个分片。按文件头统计投影、量化辅助张量和归一化，A2/A3 版为 **51.58 MB**，950DT 版为 **205.79 MB**，差 **154.21 MB**。[A2/A3 权重索引][int-index] · [950DT 权重索引][mx-index]

## 权重打包和缩放张量

以下是 safetensors 分片头里的磁盘 dtype 和形状。专家示例取第 0 层的第 0 个路由专家，QSA 示例取第 3 层。`I8` 和 `U8` 在专家权重行是打包容器，每个字节容纳两个 4-bit 值。[A2/A3 权重索引][int-index] · [950DT 权重索引][mx-index] · [INT4 实现][int4-code] · [MXFP4 实现][mx4-code]

| 张量 | Atlas A2/A3 | Ascend 950DT（A5） |
| --- | --- | --- |
| 专家的 `gate_proj.weight`、`up_proj.weight` | I8 `[320, 2560]` | U8 `[640, 1280]` |
| 上述两投影各自的 `weight_scale` | F32 `[640, 1]` | U8 `[640, 80]`，编码 E8M0 |
| 上述两投影各自的 `weight_offset`、`scale_bias` | 各为 F32 `[640, 1]` | 无 |
| 专家的 `down_proj.weight` | I8 `[1280, 640]` | U8 `[2560, 320]` |
| `down_proj.weight_scale` | F32 `[2560, 1]` | U8 `[2560, 20]`，编码 E8M0 |
| `down_proj.weight_offset` | F32 `[2560, 1]` | 无 |
| `down_proj.scale_bias` | F32 `[2560, 16]` | 无 |
| QSA 的 `q_proj.weight` | I8 `[12288, 2560]` | F8_E4M3 `[12288, 2560]` |
| QSA 的 `q_proj.weight_scale` | F32 `[12288, 1]` | U8 `[12288, 80]` |
| QSA 的 `q_proj.weight_offset` | F32 `[12288, 1]` | 无 |

INT4 沿输出维打包，MXFP4 沿输入维打包。每个专家投影的原始矩阵有 `640 × 2560` 个元素，打包后为 **819,200 字节**，三个投影合计 **2,457,600 字节**。两版的 4-bit 权重主体等大，各自的数值编码、打包方向和缩放粒度不同。[INT4 实现][int4-code] · [MXFP4 实现][mx4-code]

INT 版的每个专家另存 **199,680 字节**的缩放、偏移和补偿张量，MXFP 版每个专家另存 **153,600 字节**的块缩放。INT 版行并行的 `down_proj` 沿输入维切分 `scale_bias` 的 16 段部分和，vLLM-Ascend 在加载后把本 rank 的部分和归约为算子使用的补偿值。[INT4 实现][int4-code]

## Checkpoint 的体积构成

单位为字节。合计是 safetensors 索引的 `total_size`，表示张量数据总量。GB 和 MB 按十进制换算。明细按索引键、代表性分片头和已核对的模型结构计算，MTP 注意力的整组数据从第 19 个分片直接统计。[A2/A3 权重索引][int-index] · [950DT 权重索引][mx-index]

| 张量组 | Atlas A2/A3 | Ascend 950DT（A5） | 950DT − A2/A3 |
| --- | ---: | ---: | ---: |
| 路由专家的 4-bit 权重主体 | 60,397,977,600 | 60,397,977,600 | 0 |
| 路由专家的缩放、偏移和补偿张量 | 4,907,335,680 | 3,774,873,600 | −1,132,462,080 |
| 12 个 QSA 层的 8-bit 投影权重 | 617,349,120 | 617,349,120 | 0 |
| 上述 QSA 投影的缩放和偏移 | 1,585,152 | 19,292,160 | +17,707,008 |
| MTP 注意力及其辅助张量 | 51,580,928 | 205,786,112 | +154,205,184 |
| PLE n-gram 嵌入表，128 片 BF16 权重 | 102,400,491,520 | 102,400,491,520 | 0 |
| 其余张量，含 PLE 元数据 | 25,820,473,592 | 25,820,473,592 | 0 |
| **合计** | **194,196,793,592** | **193,236,243,704** | **−960,549,888** |

950DT 版的专家辅助张量少 **1.13 GB**，其中一部分节省被 QSA 的块缩放和 MTP 注意力的 FP32 权重抵消。因此总量是 **194.20 GB 对 193.24 GB**，相差 **0.96 GB**。两版 4-bit 权重主体均约占总张量字节的 **31%**。[A2/A3 权重索引][int-index] · [950DT 权重索引][mx-index]

PLE n-gram 嵌入表单独占约 **102.4 GB**，超过 checkpoint 张量数据的一半。每片 BF16 表为 `[2500012, 160]`，另有 3 个 INT64 元数据张量合计 280 字节。教程启用了 `--engram-config` 的 `cpu_offload`，Qwen4Exp 的 PLE 路径会将该嵌入表分配在注册的主机内存中。设备显存还取决于并行切分、KV Cache 和运行时缓冲区。[单节点示例][single] · [PLE 卸载选择][vllm-ple] · [Ascend PLE 适配][ascend-ple] · [主机表分配][ple-host]

## 量化加载和算子路径

两版的启动参数都使用 `--quantization ascend`。vLLM-Ascend 读取模型目录的 `quant_model_description.json`，根据层名匹配量化类型，再从注册表选择实现。因此，同一个启动参数会按 checkpoint 选择相应的量化方案。[ModelSlim 配置加载][load-code]

| 层和方案 | 激活处理 | 权重和算子路径 |
| --- | --- | --- |
| 路由专家 `W4A8_DYNAMIC` | `npu_dynamic_quant` 动态产生 INT8 | 加载后重排打包权重及 scale，使用 INT4 分组矩阵乘或融合路径 |
| 路由专家 `W4A8_MXFP` | `npu_dynamic_mx_quant` 动态产生 FP8 E4M3 | 使用 `float4_e2m1fn_x2` 表示打包 FP4，分组矩阵乘接收 E8M0 scale，另有融合路径 |
| 注意力投影 `W8A8_DYNAMIC` | 按 token 动态量化到 INT8 | INT8 权重，按输出通道缩放 |
| 注意力投影 `W8A8_MXFP8` | 动态 MX 量化到 FP8 E4M3FN | FP8 E4M3FN 权重，按 32 个输入元素分组缩放 |

INT 版 MoE 实现要求按通道量化，遇到正数 `group_size` 会拒绝加载。该 ModelSlim 路径在未启用专家并行时限制 TP 最大为 16。MXFP 版的默认块大小为 32。文件头描述磁盘布局，加载后还会按算子需要做转置、重排或格式转换。[INT4 实现][int4-code] · [MXFP4 实现][mx4-code] · [INT8 实现][int8-code] · [MXFP8 实现][mx8-code]

在 `releases/v0.32.0rc` 的设备能力表里，`CANN_MEGAMOE_MXFP`、`FP8_ATTENTION`、`DYNAMIC_MX_QUANT_FUSION` 和 `ENGRAM_MXFP8` 登记在 A5 配置中。这个表描述的是该版本软件栈的具体代码路径。教程给出各硬件对应的 checkpoint，跨代加载以及相关算子能否执行仍需在目标设备上验证。[设备能力表][hardware] · [Ascend 950 支持路线图][a5-roadmap]

## 部署和 PD 分离

### 单节点示例

| 官方教程 §5.1 | Atlas A2/A3 | Ascend 950DT（A5） |
| --- | --- | --- |
| 并行 | TP8 × DP1，启用 EP | TP4 × DP1，启用 EP |
| `--max-model-len` | 131,072 | 141,312 |
| `--max-num-seqs` | 8 | 32 |
| `--max-num-batched-tokens` | 4,096 | 4,096 |
| `--gpu-memory-utilization` | 0.93 | 0.90 |
| Mamba cache 模式 | 显式设置 `align` | 此示例未显式设置 |
| 静态内核 | A2 关闭，A3 开启 | 开启 |

两版示例都设置 `VLLM_USE_MODELSCOPE=True` 和 `VLLM_USE_V2_MODEL_RUNNER=1`，并启用前缀缓存、异步调度和 PLE CPU 卸载。两版都设置 `qwen3_5_mtp` 和 `num_speculative_tokens=3`，每轮最多提出 3 个推测 token。表中的并行度与资源参数属于教程示例。[官方教程 §5.1][single]

### 基础 PD 分离

| 官方教程 §5.2 | Prefill | Decode | 主机 |
| --- | --- | --- | --- |
| A2，`w4a8` | TP4 × PP2 × DP1 | TP2 × DP4 | 两台 8 卡主机，各跑一个角色 |
| A3，`w4a8` | TP2 × PP4 × DP1 | TP2 × DP4 | 一台 16 卡主机，每个角色 8 卡 |
| 950DT，`w4a8-mxfp` | TP2 × DP2 | TP2 × DP2 | 一台 8 卡主机，每个角色 4 卡 |

教程要求 Prefill 和 Decode 加载**同一份 checkpoint**。如果在 A2/A3 与 950DT 做异构 PD，并分别加载 INT 版和 MXFP 版，这个组合超出了教程的验证范围。跨代加载、KV Cache 交接和端到端输出分别需要在目标拓扑上验证。[官方教程 §3.1][weights] · [基础 PD 分离示例][basic-pd]

官方教程还分别给出约 10K 的图文请求、约 1M 的长上下文和 MemCache 三级 KV Cache 池化示例。长上下文示例包含 YaRN 扩展，也为 MTP draft 位置缓存提出了运行时版本要求。这些场景的切分和缓存参数以各节示例为准。[官方教程 §5.3–§5.5][tutorial]

## 模型卡精度数据

| 权重 | GPQA Diamond | 测试硬件 | MTP 和异步调度 |
| --- | --- | --- | --- |
| `w4a8` | 90.91%（180/198） | 8 卡 Ascend 910 | MTP=3，异步开启 |
| `w4a8-mxfp` | 91.41%（181/198） | 4 卡 Atlas 850E（950DT），TP4 + EP | MTP 和异步均关闭 |

两份模型卡均使用 AIS Bench 的 0-shot CoT 设置，输出上限 65,536 tokens，batch size 32，`temperature=1.0`、`top_p=0.95`、`top_k=20`。模型卡引用的基座精度为 91.7%。两版测试相差 1 道题，硬件、MTP 和异步设置也有差异，适合按各自的部署配置解读。[A2/A3 模型卡][int-card] · [950DT 模型卡][mx-card]

官方教程 §7.1 另列出 A2、A3、950DT 的参考成绩 90.4%、90.91%、91.2%，其中明确注明 A3 的 90.91% 来自 **W8A8、TP8 × DP1**。上表的 A2/A3 版 90.91% 来自 **W4A8 权重模型卡**。按来源和配置引用这两组数据，可区分相同数字对应的评测条件。[官方教程 §7.1][tutorial] · [A2/A3 模型卡][int-card]

## 复核范围与复现

复核日期为 2026-11-24。对照版本为 vLLM-Ascend 中文教程 `v0.32.0rc` 和 `releases/v0.32.0rc` 分支的 `5db03915c`。本文比对了两份 `config.json`、量化清单和 safetensors 索引，并抽查了各自第 1、2、19、23 个分片的文件头。逐分片统计和初始读取脚本见同目录的分析。[另一份权重分析](qwen38-a2-a5-weights.md)

复核磁盘数据时，先用索引的 `weight_map` 定位分片，再用 HTTP Range 取分片开头 8 字节。以小端无符号整数解出 JSON 头长，继续读取对应头部区间。张量的字节数为 `data_offsets[1] - data_offsets[0]`。全分片求和可与索引的 `metadata.total_size` 交叉核对。[Safetensors 格式说明][safetensors] · [A2/A3 权重索引][int-index] · [950DT 权重索引][mx-index]

本次复核覆盖 checkpoint 元数据和源码实现。两个 checkpoint 的同名张量若要逐值比较，需要读取实际权重数据。跨硬件加载、异构 PD、吞吐、显存占用和 MTP 接受率仍待设备实测。复现量化过程还需要模型卡所引用的量化配置和校准数据。[A2/A3 模型卡][int-card] · [950DT 模型卡][mx-card]

[tutorial]: https://docs.vllm.ai/projects/ascend/zh-cn/v0.32.0rc/tutorials/models/Qwen3.8-Flash-Next.html
[weights]: https://docs.vllm.ai/projects/ascend/zh-cn/v0.32.0rc/tutorials/models/Qwen3.8-Flash-Next.html#31
[single]: https://docs.vllm.ai/projects/ascend/zh-cn/v0.32.0rc/tutorials/models/Qwen3.8-Flash-Next.html#51
[basic-pd]: https://docs.vllm.ai/projects/ascend/zh-cn/v0.32.0rc/tutorials/models/Qwen3.8-Flash-Next.html#52
[int-config]: https://www.modelscope.cn/models/Eco-Tech/Qwen3.8-Flash-Next-w4a8/resolve/master/config.json
[mx-config]: https://www.modelscope.cn/models/Eco-Tech/Qwen3.8-Flash-Next-w4a8-mxfp/resolve/master/config.json
[int-quant]: https://www.modelscope.cn/models/Eco-Tech/Qwen3.8-Flash-Next-w4a8/resolve/master/quant_model_description.json
[mx-quant]: https://www.modelscope.cn/models/Eco-Tech/Qwen3.8-Flash-Next-w4a8-mxfp/resolve/master/quant_model_description.json
[int-card]: https://www.modelscope.cn/models/Eco-Tech/Qwen3.8-Flash-Next-w4a8/resolve/master/README.md
[mx-card]: https://www.modelscope.cn/models/Eco-Tech/Qwen3.8-Flash-Next-w4a8-mxfp/resolve/master/README.md
[int-index]: https://www.modelscope.cn/models/Eco-Tech/Qwen3.8-Flash-Next-w4a8/resolve/master/quant_model_weights.safetensors.index.json
[mx-index]: https://www.modelscope.cn/models/Eco-Tech/Qwen3.8-Flash-Next-w4a8-mxfp/resolve/master/quant_model_weights.safetensors.index.json
[load-code]: https://github.com/vllm-project/vllm-ascend/blob/5db03915c08325cc0022a5adf6e25dd4f267ec69/vllm_ascend/quantization/configs/modelslim_config.py
[int4-code]: https://github.com/vllm-project/vllm-ascend/blob/5db03915c08325cc0022a5adf6e25dd4f267ec69/vllm_ascend/quantization/methods/w4a8/w4a8.py
[mx4-code]: https://github.com/vllm-project/vllm-ascend/blob/5db03915c08325cc0022a5adf6e25dd4f267ec69/vllm_ascend/quantization/methods/w4a8/w4a8_mxfp4.py
[int8-code]: https://github.com/vllm-project/vllm-ascend/blob/5db03915c08325cc0022a5adf6e25dd4f267ec69/vllm_ascend/quantization/methods/w8a8/w8a8_dynamic.py
[mx8-code]: https://github.com/vllm-project/vllm-ascend/blob/5db03915c08325cc0022a5adf6e25dd4f267ec69/vllm_ascend/quantization/methods/w8a8/w8a8_mxfp8.py
[hardware]: https://github.com/vllm-project/vllm-ascend/blob/5db03915c08325cc0022a5adf6e25dd4f267ec69/vllm_ascend/device/hardware_profile.py
[ascend-ple]: https://github.com/vllm-project/vllm-ascend/blob/5db03915c08325cc0022a5adf6e25dd4f267ec69/vllm_ascend/models/qwen4_exp/ple.py
[ple-host]: https://github.com/vllm-project/vllm-ascend/blob/5db03915c08325cc0022a5adf6e25dd4f267ec69/vllm_ascend/models/qwen4_exp/ple_embedding.py
[vllm-ple]: https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/models/qwen4_exp/amd/ple_layer.py#L244-L249
[a5-roadmap]: https://github.com/vllm-project/vllm-ascend/issues/7157
[safetensors]: https://github.com/safetensors/safetensors#format
