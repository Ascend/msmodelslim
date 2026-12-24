# 量化算法总览

msModelSlim 支持多种先进的量化算法，涵盖了从离群值抑制到低比特优化的各个环节。下表按类别总结了目前支持的核心算法及其主要特性。

> **阅读建议**：每个算法目录包含“词条”和“使用指南”两类文档。词条只介绍算法定义、原理、性质、适用场景与关联知识；使用指南面向入门用户，重点解释配置参数的含义、推荐起步值以及何时调整。需要查询完整字段类型、默认值和高级任务级配置时，请继续阅读《[modelslim_v1 配置说明](../../api_reference/config/quant/modelslim_v1.md)》。

## 1. 离群值抑制算法

离群值抑制算法旨在平滑激活值的分布，减少量化带来的精度损失。

| 算法名称 | 核心思想 | 适用场景 | 词条 | 使用指南 |
| :--- | :--- | :--- | :--- | :--- |
| **QuaRot** | 应用正交旋转矩阵平滑激活值分布 | 抑制激活离群值，提升精度 | [QuaRot 词条](quarot/term_quarot.md) | [QuaRot 使用指南](quarot/usage_quarot.md) |
| **OSCAR** | 基于校准数据拟合 Q/K 共享旋转与 Attention 加权 V 旋转 | Attention 激活离群明显、需要数据驱动旋转的低比特量化 | [OSCAR 词条](oscar/term_oscar.md) | [OSCAR 使用指南](oscar/usage_oscar.md) |
| **Adapt Rotation** | 在 QuaRot 基础上使用基于校准数据迭代优化 Hadamard 旋转矩阵 | 优化旋转矩阵，进一步提升低比特量化精度 | [Adapt Rotation 词条](adapt_rotation/term_adapt_rotation.md) | [Adapt Rotation 使用指南](adapt_rotation/usage_adapt_rotation.md) |
| **SmoothQuant** | 协同缩放激活与权重，平滑离群值 | 抑制激活离群值 | [SmoothQuant 词条](smooth_quant/term_smooth_quant.md) | [SmoothQuant 使用指南](smooth_quant/usage_smooth_quant.md) |
| **Iterative Smooth** | 迭代式平滑缩放，更精细的分布调整 | 复杂分布下的精度优化 | [Iterative Smooth 词条](iterative_smooth/term_iterative_smooth.md) | [Iterative Smooth 使用指南](iterative_smooth/usage_iterative_smooth.md) |
| **Flex Smooth Quant** | 二阶段网格搜索自动寻找最优 alpha/beta | 灵活适配不同架构 | [Flex Smooth Quant 词条](flex_smooth_quant/term_flex_smooth_quant.md) | [Flex Smooth Quant 使用指南](flex_smooth_quant/usage_flex_smooth_quant.md) |
| **Flex AWQ SSZ** | 结合 AWQ 与 SSZ，使用真实量化器评估误差 | 自动搜索最优平滑参数 | [Flex AWQ SSZ 词条](flex_awq_ssz/term_flex_awq_ssz.md) | [Flex AWQ SSZ 使用指南](flex_awq_ssz/usage_flex_awq_ssz.md) |
| **KV Smooth** | 针对 KV Cache 的平滑抑制算法 | 降低 KV Cache 显存占用 | [KV Smooth 词条](kv_smooth/term_kv_smooth.md) | [KV Smooth 使用指南](kv_smooth/usage_kv_smooth.md) |
| **AWQ** | 基于激活值统计特征网格搜索最优缩放因子 | 自动搜索最优平滑参数 | [AWQ 词条](awq_smooth/term_awq_smooth.md) | [AWQ 使用指南](awq_smooth/usage_awq_smooth.md) |
| **OASQ** | 按通道 z-score 识别离群并分流平滑尺度 | 激活通道离群明显的前置抑制 | [OASQ 词条](oasq/term_oasq.md) | [OASQ 使用指南](oasq/usage_oasq.md) |

## 2. 量化算法

包含权重量化、激活量化以及针对特定结构的量化方案。

| 算法名称 | 类型 | 核心思想 | 适用场景 | 词条 | 使用指南 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **AutoRound** | 权重量化优化 | 基于 SignSGD 优化舍入偏移，降低重构误差 | 4bit 等超低比特量化 | [AutoRound 词条](autoround/term_autoround.md) | [AutoRound 使用指南](autoround/usage_autoround.md) |
| **Trainable Linear Quant** | 权重量化优化 | 块级训练 + 可插拔 OP（范围/舍入/可选平滑）优化线性量化参数 | 主要用于 W4A4 等极低比特；显存与耗时较高 | [Trainable Linear Quant 词条](trainable_linear_quant/term_trainable_linear_quant.md) | [Trainable Linear Quant 使用指南](trainable_linear_quant/usage_trainable_linear_quant.md) |
| **FA3 Quant** | 激活量化 | 针对 Attention 激活的 per-head INT8 量化 | 长序列、MLA 架构模型 | [FA3 Quant 词条](fa3_quant/term_fa3_quant.md) | [FA3 Quant 使用指南](fa3_quant/usage_fa3_quant.md) |
| **GPTQ** | 权重量化优化 | 通过逐列优化和误差补偿最小化量化误差 | 高精度权重量化需求 | [GPTQ 词条](gptq/term_gptq.md) | [GPTQ 使用指南](gptq/usage_gptq.md) |
| **KVCache Quant** | KV Cache 量化 | 针对 KV Cache 的量化方案 | 提升长序列推理效率 | [KVCache Quant 词条](kvcache_quant/term_kvcache_quant.md) | [KVCache Quant 使用指南](kvcache_quant/usage_kvcache_quant.md) |
| **Linear Quant** | 基础量化 | 对线性层进行权重量化和激活量化 | 基础量化场景 | [Linear Quant 词条](linear_quant/term_linear_quant.md) | [Linear Quant 使用指南](linear_quant/usage_linear_quant.md) |
| **PDMIX** | 混合阶段量化 | Prefilling 使用动态量化，Decoding 使用静态量化 | 大模型推理加速，平衡精度与性能 | [PDMIX 词条](pdmix/term_pdmix.md) | [PDMIX 使用指南](pdmix/usage_pdmix.md) |
| **Histogram** | 激活量化 | 分析直方图分布，搜索最优截断区间 | 过滤离群值，提高精度 | [Histogram 词条](histogram_activation_quantization/term_histogram_activation_quantization.md) | [Histogram 使用指南](histogram_activation_quantization/usage_histogram_activation_quantization.md) |
| **MinMax** | 基础量化 | 统计最大最小值确定量化范围 | 基础量化场景，计算开销低 | [MinMax 词条](minmax/term_minmax.md) | [MinMax 使用指南](minmax/usage_minmax.md) |
| **HQQ** | 权重量化 | 半二次分裂迭代优化量化 offset，免校准 | 免校准 W8A16 权重量化，无需校准数据 | [HQQ 词条](hqq/term_hqq.md) | [HQQ 使用指南](hqq/usage_hqq.md) |
| **HiF4 Sweep** | 权重量化 | 按 block 搜索缩放参数，降低 HiF4 权重重构误差 | HiF4 权重量化 | [HiF4 Sweep 词条](hif4_sweep/term_hif4_sweep.md) | [HiF4 Sweep 使用指南](hif4_sweep/usage_hif4_sweep.md) |
| **SSZ** | 权重量化 | 迭代搜索最优缩放因子和偏移量 | 权重分布不均的精度优化 | [SSZ 词条](ssz/term_ssz.md) | [SSZ 使用指南](ssz/usage_ssz.md) |
| **LAOS** | 联合方案（LLM） | Adapt Rotation + AutoRound，面向大语言模型 W4A4 等极低比特 | LLM 极致压缩 | [LAOS 词条](laos/term_laos.md) | [LAOS 使用指南](laos/usage_laos.md) |
| **DAOS** | 联合方案（多模态生成） | OASQ + TLQ（Trainable Linear Quant）；可配合 FA3 做 FA 量化加速推理 | 多模态生成低比特 | [DAOS 词条](daos/term_daos.md) | [DAOS 使用指南](daos/usage_daos.md) |
| **Float Sparse** | 稀疏化 | 基于 ADMM 算法实现模型浮点稀疏化 | 高压缩率需求 | [Float Sparse 词条](float_sparse/term_float_sparse.md) | [Float Sparse 使用指南](float_sparse/usage_float_sparse.md) |
| **SVDQuant** | 综合方案 | 离群值迁移 + SVD 低秩残差 + 残差量化 | 扩散模型等低比特量化 | [SVDQuant 词条](svdquant/term_svdquant.md) | [SVDQuant 使用指南](svdquant/usage_svdquant.md) |
| **MSE_Round** | 权重量化 | 按 block 在 ceil/floor shared exponent 间按 MSE 择优 | MXFP8 权重量化精度优化 | [MSE_Round 词条](mse_round/term_mse_round.md) | [MSE_Round 使用指南](mse_round/usage_mse_round.md) |
| **FouroverSix** | 权重量化 | 自适应选择块缩放（Scale-to-6 / Scale-to-4） | MXFP4 量化误差优化 | [FouroverSix 词条](fouroversix/term_fouroversix.md) | [FouroverSix 使用指南](fouroversix/usage_fouroversix.md) |
| **Ceil_X** | 权重量化 | ceil + 可配置除数计算 shared exponent | MXFP4 大值截断抑制 | [Ceil_X 词条](ceil_x/term_ceil_x.md) | [Ceil_X 使用指南](ceil_x/usage_ceil_x.md) |
| **DualScale** | 权重量化 | 两级粒度递进缩放，缓解异常通道 | W4A4 等低比特场景 | [DualScale 词条](dual_scale/term_dual_scale.md) | [DualScale 使用指南](dual_scale/usage_dual_scale.md) |
| **PRQuant** | 置换残差量化 | 通道缩放、通道置换与离线权重残差补偿 | | [PRQuant 词条](prquant/term_prquant.md) | [PRQuant 使用指南](prquant/usage_prquant.md) |

## 3. 敏感层分析算法

敏感层分析通过`msmodelslim analyze`在校准数据上度量各层或子结构对量化的敏感程度，得到排序结果以辅助回退与 YAML 调参。

| 算法名称 | 分析范围 | 核心思想 | 适用场景 | 词条 | 使用指南 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Std** | linear（线性层） | 用激活动态范围与标准差的比值刻画敏感度 | 量化前线性层粗筛、默认策略之一 | [Std 词条](std/term_std.md) | [Std 使用指南](std/usage_std.md) |
| **Quantile** | linear（线性层） | 基于分位数与 IQR 构造 score，对离群点相对稳健 | 激活尾部重、希望降低离群主导 | [Quantile 词条](quantile/term_quantile.md) | [Quantile 使用指南](quantile/usage_quantile.md) |
| **Kurtosis** | linear（线性层） | 估计激活峰度，识别尖峰与极端值影响 | 关注尖峰分布、配合回退或混精 | [Kurtosis 词条](kurtosis/term_kurtosis.md) | [Kurtosis 使用指南](kurtosis/usage_kurtosis.md) |
| **Attention MSE（mse）** | attn（Attention 结构） | 浮点与量化权重下 Attention 输出的 MSE | Attention 权重量化敏感度（需适配器接口） | [Attention MSE 词条](attention_mse/term_attention_mse.md) | [Attention MSE 使用指南](attention_mse/usage_attention_mse.md) |
| **层级 MSE（mse_layer_wise）** | layer（Decoder 块） | 块内选中子模块输出上 MSE 的块内均值 | 整层或整块（如 MLP / Attention 段）回退 | [层级 MSE 词条](mse_layer_wise/term_mse_layer_wise.md) | [层级 MSE 使用指南](mse_layer_wise/usage_mse_layer_wise.md) |
| **模型级 MSE（mse_model_wise）** | layer（链式前向） | 逐层量化扰动对**模型最终输出**的 MSE | 从最终隐藏状态视角看层敏感度 | [模型级 MSE 词条](mse_model_wise/term_mse_model_wise.md) | [模型级 MSE 使用指南](mse_model_wise/usage_mse_model_wise.md) |

## 4. 注意力头分析算法

注意力头分析通过 `msmodelslim analyze` 在算法自建的重复段输入上度量注意力头的跨段行为，输出需保留的KV head清单（`head.pt`），交付给 MindIE 推理框架用于长序列 KV Cache 压缩。

| 算法名称 | 分析范围 | 核心思想 | 适用场景 | 词条 | 使用指南 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **RA Compress** | attn_head（注意力头） | 基于重复段结构度量归纳头/回声头的跨段注意力强度，筛选关键KV head| 长序列 KV Cache 压缩前筛选需保留的KV head| [RA Compress 词条](ra_compress/term_ra_compress.md) | [RA Compress 使用指南](ra_compress/usage_ra_compress.md) |

## 5. 算法选择建议

初学者可优先使用《[一键量化 (V1)](../../user_guide/usage_one_click_quantization.md)》，自动集成已验证的算法组合。需要自动搜索配置时，参见《[自动调优策略总览](../tuning_strategies/README.md)》。实践配置亦可参考 `lab_practice/` 下对应 YAML。

### 5.1 量化算法

- **W8A8（INT）**：最常用 **MinMax**——统计最大最小值确定量化范围，计算开销低，适合作为默认起步方案。
- **W8A8（MXFP）**：最常用 **MinMax**，可作为起步方案。当权重舍入误差明显时，可尝试使用 **MSE_Round**。
- **W8A16**：可用 **HQQ**——半二次分裂迭代优化 offset，免校准（无需校准数据）即可完成权重量化，适合无校准数据或对量化耗时敏感的场景。
- **W4A8（INT）**：权重侧用 **SSZ** 迭代搜索缩放因子与偏移，激活 A8 仍用 **MinMax**，二者配合使用。
- **W4A4（MXFP）、W4A8（MXFP）**：权重侧优先 **Ceil_X**，用 ceil + 可配置除数收紧 shared exponent，抑制 floor 缩放带来的大值截断。
- **W4A4（INT / MXFP）**：可选用基于训练的 **Trainable Linear Quant（TLQ）** 进一步提升精度，INT 与 MXFP 均支持；TLQ 以可插拔 OP 管线组织范围/舍入（及可选可训练平滑），但对算力要求更高，量化耗时通常成倍高于其他大多数算法，选用时需权衡资源与时延。极低比特量化通常量化精度损伤较高，需结合回退才能达成目标。
- **LLM 联合低比特**：**LAOS**（Adapt Rotation + AutoRound），面向大语言模型；实践见 `lab_practice` 下对应 LLM 配方。（训练型方案耗时较长，超大模型需先评估资源）
- **多模态生成联合低比特**：**DAOS**（OASQ + TLQ；需要时再配 FA3 做 FA 量化以加速推理）。不要与 LAOS 混用任务协议或校准路径。（训练型方案耗时较长，超大模型需先评估资源）
- **长序列 / C8**：产品上将 **KVCache Quant** 与 **FA3 Quant** 都纳入 C8。前者量化写入缓存的 Key/Value，专攻缩小 KV Cache、缓解推理显存压力；后者量化 Attention 路径上的 Q/K/V 激活以加速 Attention 运算（仅支持 MLA）。二者机制不同，实践中一般只开其一，在权重和激活量化精度达标后，可按显存或算力瓶颈叠加 **KVCache Quant** 或 **FA3 Quant** 以进一步提升性能。

### 5.2 离群值抑制算法

- 常用 **Flex Smooth Quant** 与 **QuaRot**：可独立使用，也可串联叠加。前者二阶段网格搜索 alpha / beta，适配面广；后者正交旋转平滑激活离群，精度收益往往更明显，但对模型适配要求更高。
- **OASQ** 适合激活存在明显通道级离群、希望按离群/正常通道分流平滑尺度的场景，可作为后续线性量化或可训练量化的前置步骤。
- **OSCAR** 适合 Attention Q/K/V 激活通道离群明显、且模型 adapter 已实现挂点注入的场景；它使用校准数据拟合每层旋转，通常与 FA3 或线性量化组合使用。
- **Flex AWQ SSZ** 在 4bit 低精度场景下效果较好，但搜索相对较慢，适合精度优先、可接受更长量化时间的场景。

### 5.3 常用算法推荐

按推荐优先级排序，离群值抑制算法和量化算法可自由组合：

| | INT4 | MXFP4 | INT8 | MXFP8 |
| ---| --- | --- | --- | --- |
| 离群值抑制算法 | QuaRot + Flex AWQ SSZ, QuaRot, Adapt Rotation | QuaRot + Flex Smooth Quant, QuaRot, Flex Smooth Quant | QuaRot + Flex Smooth Quant, QuaRot, Flex Smooth Quant | QuaRot + Flex Smooth Quant, QuaRot |
| 量化算法 | SSZ, AutoRound | Ceil_X, MinMax | MinMax | MinMax, MSE_Round |

### 5.4 量化建议

1. 注意力层通常做高比特量化，例如当量化目标为 W4A8 时，注意力层通常量化为 W8A8；
2. MoE 层可做低比特量化，其中路由专家可量化为低比特，共享专家可优先量化为高比特；
3. 视觉塔通常不做量化。

### 5.5 敏感层分析

当前敏感层分析支持按 `linear` / `layer` / `attn` 三种范围在校准数据上度量敏感度，并据此做对应粒度的回退、混精调参。使用指南：《[线性层](../../user_guide/usage_sensitive_linear_analysis.md)》、《[层级](../../user_guide/usage_sensitive_layer_analysis.md)》、《[Attention](../../user_guide/usage_sensitive_attn_analysis.md)》。

- **linear**（线性层）：首选 **Kurtosis**，用激活峰度刻画尖峰与尾部影响，辅助识别需回退或提升位宽的线性层。
- **layer**（Decoder 块）：首选 **mse_layer_wise**，适合整层 / 整块（如 MLP、Attention 段）回退。
- **attn**（Attention 结构）：首选 **Attention MSE（mse）**，主要用于配合 **FA3 Quant** 识别需回退的 Attention 模块（需适配器接口）。

若目标是长序列 KV Cache 压缩前的注意力头筛选（`attn_head`），则使用 **RA Compress**：按重复段结构筛选归纳头 / 回声头，产出交付给后续 MindIE 推理框架的 `head.pt` 关键头清单（仅支持 LLM，校准输入由算法在运行时自行构造，无需 `--calibration_dataset`）。该范围产出的是交付件而非敏感度排序，不用于回退或混精调参，算法说明见《[4. 注意力头分析算法](#4-注意力头分析算法)》，使用指南见《[Attention Head](../../user_guide/usage_sensitive_attn_head_analysis.md)》。
