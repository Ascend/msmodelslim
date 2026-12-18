# MiniMax-M3 / MiniMax-M3.1-Flash 量化案例

## 模型介绍

[MiniMax-M3](https://huggingface.co/MiniMaxAI/MiniMax-M3-preview) 与 [MiniMax-M3.1-Flash](https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash) 是 MiniMax 开源的视觉-语言模型，采用 60 层混合专家（MoE）架构，支持多模态理解和长上下文推理。

MiniMax-M3.1-Flash 的原生权重为混合量化格式：路由专家使用 `NVFP4_CT`，shared experts、稠密 MLP、attention 和 DSpark 使用 `MXFP8_CT`。msModelSlim 在逐层加载原生 checkpoint 时在线完成 NVFP4/MXFP8 反量化，不需要先生成独立的 BF16 中间权重目录；如果输入已经是 BF16 checkpoint，则跳过在线反量化。

## 环境配置

- 基础环境配置请参考[安装指南](../../../docs/zh/install_guide/install_guide.md)。
- MiniMax-M3 使用 transformers 5.12.0：

  ```bash
  pip install transformers==5.12.0
  ```

- MiniMax-M3.1-Flash 使用 transformers 5.19.0：

  ```bash
  pip install transformers==5.19.0
  ```

- 两个版本的 indexer block mask 语义不同：MiniMax-M3/5.12 使用所有 indexer head 合并后的 `[B, Sq, topk]`，MiniMax-M3.1-Flash/5.19 使用 per-indexer-head 的 `[B, H_idx, Sq, topk]`。量化时需要在对应版本下校准。

## 当前量化方法

| 模型 | 输入权重 | 量化方式 | 推理支持 | 配置 |
|------|----------|----------|----------|------|
| MiniMax-M3-preview | BF16 | W8A8 INT8 | vLLM Ascend | [minimax_m3_w8a8.yaml](../../../lab_practice/minimax_m3/minimax_m3_w8a8.yaml) |
| MiniMax-M3.1-Flash | `NVFP4_CT` + `MXFP8_CT` 或 BF16 | W8A8 INT8 | vLLM Ascend，Atlas A2/A3 | [minimax_m3_1_w8a8.yaml](../../../lab_practice/minimax_m3/minimax_m3_1_w8a8.yaml) |
| MiniMax-M3.1-Flash | `NVFP4_CT` + `MXFP8_CT` 或 BF16 | W8A8 MXFP8 | vLLM Ascend，Ascend 950 | [minimax_m3_1_w8a8_mxfp8.yaml](../../../lab_practice/minimax_m3/minimax_m3_1_w8a8_mxfp8.yaml) |
| MiniMax-M3.1-Flash | `NVFP4_CT` + `MXFP8_CT` 或 BF16 | W4A8：路由专家 INT4/INT8，attention 权重 BF16 | vLLM Ascend，Atlas A2/A3 | [minimax_m3_1_w4a8.yaml](../../../lab_practice/minimax_m3/minimax_m3_1_w4a8.yaml) |
| MiniMax-M3.1-Flash | `NVFP4_CT` + `MXFP8_CT` 或 BF16 | W4A8C8：路由专家 INT4/INT8，attention 权重 BF16，FA3 C8 | vLLM Ascend，Atlas A2/A3 | [minimax_m3_1_w4a8c8.yaml](../../../lab_practice/minimax_m3/minimax_m3_1_w4a8c8.yaml) |
| MiniMax-M3.1-Flash | `NVFP4_CT` + `MXFP8_CT` 或 BF16 | W4A4：路由专家 MXFP4，其余量化 Linear MXFP8，C4 由框架开启 | vLLM Ascend，Ascend 950 | [minimax_m3_1_w4a4.yaml](../../../lab_practice/minimax_m3/minimax_m3_1_w4a4.yaml) |

> `--model_path` 可以直接指向原生 MiniMax-M3.1-Flash 权重，也可以指向 BF16 权重。原生 NVFP4/MXFP8 sidecar 会在模型适配器逐层加载时自动消费并移除。

## 量化权重生成

请将 `${MODEL_PATH}` 替换为输入权重路径，`${SAVE_PATH}` 替换为量化权重保存路径。加载自定义模型时使用 `trust_remote_code=true`。

`--config` 与 `--quant_type` 互斥：使用显式配置时只传 `--config`；使用一键匹配时传 `--quant_type`，并按需传 `--tags`。

`w4a8`、`w4a8c8` 和 `w4a4` 分别匹配对应的 checkpoint 量化方案。C4/C8（包括 KV cache 精度）不新增 msModelSlim quant type，部署时由推理框架指定。当前实践分别声明了 Atlas A2/A3 和 Ascend 950 的 `verified_tags`，可通过 `--quant_type` 和 `--tags` 一键匹配。

### MiniMax-M3 W8A8

MiniMax-M3 已集成至[一键量化](../../../docs/zh/user_guide/usage_one_click_quantization.md)：

```shell
msmodelslim quant \
    --model_path ${MODEL_PATH} \
    --save_path ${SAVE_PATH} \
    --device npu \
    --model_type MiniMax-M3 \
    --quant_type w8a8 \
    --trust_remote_code true
```

使用自定义配置时：

```shell
msmodelslim quant \
    --model_path ${MODEL_PATH} \
    --save_path ${SAVE_PATH} \
    --device npu \
    --model_type MiniMax-M3 \
    --config lab_practice/minimax_m3/minimax_m3_w8a8.yaml \
    --trust_remote_code true
```

### MiniMax-M3.1-Flash W8A8 INT8

Atlas A3：

```shell
msmodelslim quant \
    --model_path ${MODEL_PATH} \
    --save_path ${SAVE_PATH} \
    --device npu \
    --model_type MiniMax-M3.1-Flash \
    --quant_type w8a8 \
    --tags vLLM-Ascend Atlas_A3_Inference \
    --trust_remote_code true
```

Atlas A2 将 `Atlas_A3_Inference` 替换为 `Atlas_A2_Inference`。

使用显式配置时：

```shell
msmodelslim quant \
    --model_path ${MODEL_PATH} \
    --save_path ${SAVE_PATH} \
    --device npu \
    --model_type MiniMax-M3.1-Flash \
    --config lab_practice/minimax_m3/minimax_m3_1_w8a8.yaml \
    --trust_remote_code true
```

该配置对 attention、indexer、稠密/shared MLP 和路由专家执行 W8A8 INT8 量化，router、norm、embedding、lm_head、vision/projector 保持浮点，DSpark 单独导出为 BF16。

### MiniMax-M3.1-Flash W8A8 MXFP8

```shell
msmodelslim quant \
    --model_path ${MODEL_PATH} \
    --save_path ${SAVE_PATH} \
    --device npu \
    --model_type MiniMax-M3.1-Flash \
    --quant_type w8a8 \
    --tags vLLM-Ascend Ascend_950 \
    --trust_remote_code true
```

使用显式配置时：

```shell
msmodelslim quant \
    --model_path ${MODEL_PATH} \
    --save_path ${SAVE_PATH} \
    --device npu \
    --model_type MiniMax-M3.1-Flash \
    --config lab_practice/minimax_m3/minimax_m3_1_w8a8_mxfp8.yaml \
    --trust_remote_code true
```

该配置对主干可量化 Linear 使用 MXFP8 per-block 量化，norm、embedding、lm_head、vision/projector 和 router 保持浮点。

### MiniMax-M3.1-Flash W4A8

Atlas A3：

```shell
msmodelslim quant \
    --model_path ${MODEL_PATH} \
    --save_path ${SAVE_PATH} \
    --device npu \
    --model_type MiniMax-M3.1-Flash \
    --quant_type w4a8 \
    --tags vLLM-Ascend Atlas_A3_Inference \
    --trust_remote_code true
```

Atlas A2 将 `Atlas_A3_Inference` 替换为 `Atlas_A2_Inference`。

使用显式配置时：

```shell
msmodelslim quant \
    --model_path ${MODEL_PATH} \
    --save_path ${SAVE_PATH} \
    --device npu \
    --model_type MiniMax-M3.1-Flash \
    --config lab_practice/minimax_m3/minimax_m3_1_w4a8.yaml \
    --trust_remote_code true
```

该方案与 W4A8C8 的权重量化策略一致，但不包含 `fa3_quant`：

- 路由专家使用 W4A8 INT4/INT8；layer 57、58、59 的路由专家回退到 W8A8 INT8。
- attention 的 q/k/v/o 和 indexer q/k 投影保持 BF16。
- 稠密 MLP、shared experts 使用 W8A8 INT8；router、norm、embedding、lm_head、vision/projector 保持浮点。

### MiniMax-M3.1-Flash W4A8C8

Atlas A3：

```shell
msmodelslim quant \
    --model_path ${MODEL_PATH} \
    --save_path ${SAVE_PATH} \
    --device npu \
    --model_type MiniMax-M3.1-Flash \
    --quant_type w4a8c8 \
    --tags vLLM-Ascend Atlas_A3_Inference \
    --trust_remote_code true
```

Atlas A2 将 `Atlas_A3_Inference` 替换为 `Atlas_A2_Inference`。

使用显式配置时：

```shell
msmodelslim quant \
    --model_path ${MODEL_PATH} \
    --save_path ${SAVE_PATH} \
    --device npu \
    --model_type MiniMax-M3.1-Flash \
    --config lab_practice/minimax_m3/minimax_m3_1_w4a8c8.yaml \
    --trust_remote_code true
```

该方案的主要精度层级如下：

- 路由专家使用 W4A8 INT4/INT8；layer 57、58、59 的路由专家回退到 W8A8 INT8。
- attention 的 q/k/v/o 和 indexer q/k 不进入 `linear_quant`，投影权重保持 BF16。
- FA3 的 Q/K 使用动态 per-token INT8，V 使用 per-channel INT8，KV cache 使用 INT8。
- 稠密 MLP、shared experts 使用 W8A8 INT8；router、norm、embedding、lm_head、vision/projector 保持浮点。
- attention 投影权重 BF16 与 FA3 C8 同时存在：前者描述 Linear 权重精度，后者描述送入 attention kernel 的激活和 KV cache 精度。

### MiniMax-M3.1-Flash W4A4

```shell
msmodelslim quant \
    --model_path ${MODEL_PATH} \
    --save_path ${SAVE_PATH} \
    --device npu \
    --model_type MiniMax-M3.1-Flash \
    --quant_type w4a4 \
    --tags vLLM-Ascend Ascend_950 \
    --trust_remote_code true
```

使用显式配置时：

```shell
msmodelslim quant \
    --model_path ${MODEL_PATH} \
    --save_path ${SAVE_PATH} \
    --device npu \
    --model_type MiniMax-M3.1-Flash \
    --config lab_practice/minimax_m3/minimax_m3_1_w4a4.yaml \
    --trust_remote_code true
```

该方案为混合 MXFP 量化：

- 路由专家使用 W4A4 MXFP4 per-block，激活使用 MinMax，权重使用 Ceil-X，默认 `ceil_x_value=7.25`，并启用 6.0 到 12.0 的搜索。
- attention、indexer、稠密 MLP 和 shared experts 使用 W8A8 MXFP8 per-block。
- router、norm、embedding、lm_head、vision/projector 保持浮点。
- 该配置不包含 FA3/KV cache 量化配置。C4 由推理框架在部署时指定，不需要额外的 msModelSlim quant type。

**说明：** 量化得到的 W4A4（MXFP4）权重同样支持 W4A4C8 和 W4A4C4 部署。由于 C4/C8（含 KV Cache 精度）由推理框架侧在部署时使能，精度损失相对较小，权重侧无需做额外处理（如针对 KV Cache 的校准选层），因此 W4A4C8、W4A4C4 与 W4A4 使用同一份量化命令与配置文件，可直接复用上述流程。

## 输出说明

量化结果使用 AscendV1 格式保存，输出目录包含：

- `quant_model_weights-*.safetensors`
- `quant_model_weights.safetensors.index.json`
- `quant_model_description.json`
- `config.json`
- DSpark 权重目录和 QuaRot 旋转信息（按配置生成）

MiniMax-M3.1-Flash 的 DSpark draft 不参与 QuaRot 旋转，按 BF16 单独导出。生成后的权重可用于 vLLM Ascend 推理。
