# GLM5-MOE 量化说明

## 模型介绍

[GLM-5](https://huggingface.co/zai-org/GLM-5)是智谱 AI 于 2026 年 2 月 1 日发布的开源旗舰大语言模型，与 GLM-4.5 相比，GLM-5 的参数规模从 355B 扩展至 744B ，预训练数据量也从 23 万亿个 token 增加到 28.5 万亿个 token。GLM-5 还集成了 DeepSeek 稀疏注意力机制 (DSA)，在大幅降低部署成本的同时，保持了长时域上下文处理能力。

## 使用前准备

- 安装 msModelSlim 工具，详情请参见[《msModelSlim工具安装指南》](../../docs/zh/install_guide/install_guide.md)。
- GLM-5、GLM-5.1 需要配置安装 transformers 5.4.0 版本：

  ```bash
  pip install transformers==5.4.0
  ```

- GLM-5.2 需要配置安装 transformers 5.12.0 版本：

  ```bash
  pip install transformers==5.12.0
  ```

- GLM-5.3 需要配置安装 transformers 5.15.0 版本：

  ```bash
  pip install transformers==5.15.0
  ```

- GLM-5.3-Flash（GLM-5-Next）和GLM-5.4均需安装`transformers==5.16.1`。

  ```bash
  pip install transformers==5.16.1
  ```

## 支持的模型版本与量化策略

| 模型系列 | 模型版本 | HuggingFace链接                                                 | W8A8 | W8A8C8 | W8A16 | W4A8 | W4A8C8 | W4A16 | W4A4C8  | 稀疏量化 | KV Cache | Attention | 量化命令                                          |
|---------|---------|---------------------------------------------------------------|-----|-----|-----|-----|-----|--------|------|---------|----------|-----------|-----------------------------------------------|
| **GLM5-MOE** | GLM-5.4 | <https://huggingface.co/zai-org/GLM-5.4> | ✅ |  |  |  |  |  |  |  |  |  | [W8A8](#glm-54-w8a8量化) |
| **GLM5-MOE** | GLM-5 | <https://huggingface.co/zai-org/GLM-5> | ✅ |  |  | ✅ |  |        |   |  |   |   | [W8A8](#glm-5-w8a8量化) / [W4A8](#glm-5-w4a8量化) |
| **GLM5-MOE** | GLM-5.1 | <https://huggingface.co/zai-org/GLM-5.1> | ✅ | ✅ |  | ✅ | ✅ |        | ✅ |  |   |   | [W8A8](#glm-51-w8a8量化) / [W4A8](#glm-51-w4a8量化) / [W8A8C8](#glm-51-w8a8c8量化) / [W4A8C8](#glm-51-w4a8c8量化) / [W4A4C8](#glm-51-w4a4c8-mxfp4量化) |
| **GLM5-MOE** | GLM-5.2 | <https://huggingface.co/zai-org/GLM-5.2> | ✅ | ✅ |  |  |  |        | ✅ |  |   |   | [W8A8](#glm-52-w8a8量化) / [W8A8C8](#glm-52-w8a8c8量化) / [W8A8C8 MXFP8](#glm-52-w8a8c8-mxfp8量化) / [W4A4](#glm-52-w4a4-mxfp4量化) / [W4A4C8](#glm-52-w4a4c8-mxfp4量化) |
| **GLM5-MOE** | GLM-5.3 | <https://huggingface.co/zai-org/GLM-5.3> | ✅ | ✅ |  |  |  |        | ✅ |  |   |   | [W8A8](#glm-53-w8a8量化) / [W8A8 MXFP8](#glm-53-w8a8-mxfp8量化) / [W8A8C8](#glm-53-w8a8c8量化) / [W8A8C8 MXFP8](#glm-53-w8a8c8-mxfp8量化) / [W4A4C8](#glm-53-w4a4c8-mxfp4量化) |
| **GLM5-MOE** | GLM-5.3-Flash | <https://huggingface.co/zai-org/GLM-5.3-Flash> | ✅ | ✅ |  |  |  |        | ✅ |  |   |   | [W8A8](#glm-53-flash-w8a8量化) / [W8A8C8](#glm-53-flash-w8a8量化) / [W4A4](#glm-53-flash-w4a4量化) / [W4A4C8 HiF8](#glm-53-flash-w4a4c8-hif8量化) / [浮点权重 转 MXFP8](#glm-53-flash-浮点权重-转-mxfp8) |

**说明：**

- ✅ 表示该量化策略已通过msModelSlim官方验证，功能完整、性能稳定，建议优先采用。
- 空格表示该量化策略暂未通过msModelSlim官方验证，用户可根据实际需求进行配置尝试，但量化效果和功能稳定性无法得到官方保证。
- 点击量化命令列中的链接可跳转到对应的具体量化命令。

## 一键量化生成量化权重

一键量化命令参考《[一键量化使用指南](../../docs/zh/user_guide/usage_one_click_quantization.md)》。

### GLM-5 一键量化命令示例

#### GLM-5 W8A8量化

``` bash
msmodelslim quant \
  --model_path ${MODEL_PATH} \
  --save_path ${SAVE_PATH} \
  --device npu \
  --device_id 0 1 2 3 4 5 6 7 \
  --model_type GLM-5 \
  --quant_type w8a8 \
  --trust_remote_code true
```

- 其中`MODEL_PATH`为GLM-5模型的路径，`SAVE_PATH`为量化后的权重保存路径。
- 该一键量化命令匹配使用的量化配置文件为[glm_5_w8a8.yaml](../../lab_practice/glm_5/glm_5_w8a8.yaml)，可以在其中查看具体的量化策略。

#### GLM-5 W4A8量化

``` bash
msmodelslim quant \
  --model_path ${MODEL_PATH} \
  --save_path ${SAVE_PATH} \
  --device npu \
  --device_id 0 1 2 3 4 5 6 7 \
  --model_type GLM-5 \
  --quant_type w4a8 \
  --trust_remote_code true
```

- 其中`MODEL_PATH`为GLM-5模型的路径，`SAVE_PATH`为量化后的权重保存路径。
- 该一键量化命令匹配使用的量化配置文件为[glm_5_w4a8.yaml](../../lab_practice/glm_5/glm_5_w4a8.yaml)，可以在其中查看具体的量化策略。

### GLM-5.1 一键量化命令示例

#### GLM-5.1 W8A8量化

``` bash
msmodelslim quant \
  --model_path ${MODEL_PATH} \
  --save_path ${SAVE_PATH} \
  --device npu \
  --device_id 0 1 2 3 4 5 6 7 \
  --model_type GLM-5.1 \
  --quant_type w8a8 \
  --trust_remote_code true
```

- 其中`MODEL_PATH`为GLM-5.1模型的路径，`SAVE_PATH`为量化后的权重保存路径。
- 该一键量化命令匹配使用的量化配置文件为[glm_5_1_w8a8.yaml](../../lab_practice/glm_5/glm_5_1_w8a8.yaml)，可以在其中查看具体的量化策略。

#### GLM-5.1 W4A8量化

``` bash
msmodelslim quant \
  --model_path ${MODEL_PATH} \
  --save_path ${SAVE_PATH} \
  --device npu \
  --device_id 0 1 2 3 4 5 6 7 \
  --model_type GLM-5.1 \
  --quant_type w4a8 \
  --trust_remote_code true
```

- 其中`MODEL_PATH`为GLM-5.1模型的路径，`SAVE_PATH`为量化后的权重保存路径。
- 该一键量化命令匹配使用的量化配置文件为[glm_5_1_w4a8.yaml](../../lab_practice/glm_5/glm_5_1_w4a8.yaml)，可以在其中查看具体的量化策略。

#### GLM-5.1 W8A8C8量化

``` bash
msmodelslim quant \
  --model_path ${MODEL_PATH} \
  --save_path ${SAVE_PATH} \
  --device npu \
  --device_id 0 1 2 3 4 5 6 7 \
  --model_type GLM-5.1 \
  --quant_type w8a8c8 \
  --trust_remote_code true
```

- 其中`MODEL_PATH`为GLM-5.1模型的路径，`SAVE_PATH`为量化后的权重保存路径。
- 该一键量化命令匹配使用的量化配置文件为[glm_5_1_w8a8c8.yaml](../../lab_practice/glm_5/glm_5_1_w8a8c8.yaml)，可以在其中查看具体的量化策略。

#### GLM-5.1 W4A8C8量化

``` bash
msmodelslim quant \
  --model_path ${MODEL_PATH} \
  --save_path ${SAVE_PATH} \
  --device npu \
  --device_id 0 1 2 3 4 5 6 7 \
  --model_type GLM-5.1 \
  --quant_type w4a8c8 \
  --trust_remote_code true
```

- 其中`MODEL_PATH`为GLM-5.1模型的路径，`SAVE_PATH`为量化后的权重保存路径。
- 该一键量化命令匹配使用的量化配置文件为[glm_5_1_w4a8c8.yaml](../../lab_practice/glm_5/glm_5_1_w4a8c8.yaml)，可以在其中查看具体的量化策略。

#### GLM-5.1 W4A4C8 (mxfp4)量化

``` bash
msmodelslim quant \
  --model_path ${MODEL_PATH} \
  --save_path ${SAVE_PATH} \
  --device npu \
  --device_id 0 1 2 3 4 5 6 7 \
  --model_type GLM-5.1 \
  --quant_type w4a4c8 \
  --trust_remote_code true \
  --tags vLLM-Ascend Ascend_950
```

- 其中`MODEL_PATH`为GLM-5.1模型的路径，`SAVE_PATH`为量化后的权重保存路径。
- 该一键量化命令匹配使用的量化配置文件为[glm_5_1_w4a4c8_mxfp4.yaml](../../lab_practice/glm_5/glm_5_1_w4a4c8_mxfp4.yaml)，可以在其中查看具体的量化策略。

### GLM-5.2 一键量化命令示例

#### GLM-5.2 W8A8量化

``` bash
msmodelslim quant \
  --model_path ${MODEL_PATH} \
  --save_path ${SAVE_PATH} \
  --device npu \
  --device_id 0 1 2 3 4 5 6 7 \
  --model_type GLM-5.2 \
  --quant_type w8a8 \
  --trust_remote_code true
```

- 其中`MODEL_PATH`为GLM-5.2模型的路径，`SAVE_PATH`为量化后的权重保存路径。
- 该一键量化命令匹配使用的量化配置文件为[glm_5_2_w8a8.yaml](../../lab_practice/glm_5_2/glm_5_2_w8a8.yaml)，可以在其中查看具体的量化策略。

#### GLM-5.2 W8A8C8量化

``` bash
msmodelslim quant \
  --model_path ${MODEL_PATH} \
  --save_path ${SAVE_PATH} \
  --device npu \
  --device_id 0 1 2 3 4 5 6 7 \
  --model_type GLM-5.2 \
  --quant_type w8a8c8 \
  --trust_remote_code true
```

- 其中`MODEL_PATH`为GLM-5.2模型的路径，`SAVE_PATH`为量化后的权重保存路径。
- 该一键量化命令匹配使用的量化配置文件为[glm_5_2_w8a8c8.yaml](../../lab_practice/glm_5_2/glm_5_2_w8a8c8.yaml)，可以在其中查看具体的量化策略。

#### GLM-5.2 W8A8C8 MXFP8量化

``` bash
msmodelslim quant \
  --model_path ${MODEL_PATH} \
  --save_path ${SAVE_PATH} \
  --device npu \
  --device_id 0 1 2 3 4 5 6 7 \
  --model_type GLM-5.2 \
  --quant_type w8a8c8 \
  --tags Atlas_350 \
  --trust_remote_code true
```

- 其中`MODEL_PATH`为GLM-5.2模型的路径，`SAVE_PATH`为量化后的权重保存路径。
- 该一键量化命令匹配使用的量化配置文件为[glm_5_2_w8a8c8_mxfp8.yaml](../../lab_practice/glm_5_2/glm_5_2_w8a8c8_mxfp8.yaml)，可以在其中查看具体的量化策略。

#### GLM-5.2 W4A4 (mxfp4)量化

``` bash
msmodelslim quant \
  --model_path ${MODEL_PATH} \
  --save_path ${SAVE_PATH} \
  --device npu \
  --device_id 0 1 2 3 4 5 6 7 \
  --model_type GLM-5.2 \
  --quant_type w4a4 \
  --trust_remote_code true \
  --tags vLLM-Ascend Atlas_350
```

- 其中`MODEL_PATH`为GLM-5.2模型的路径，`SAVE_PATH`为量化后的权重保存路径。
- 该一键量化命令匹配使用的量化配置文件为[glm_5_2_w4a4_mxfp4.yaml](../../lab_practice/glm_5_2/glm_5_2_w4a4_mxfp4.yaml)，可以在其中查看具体的量化策略。

#### GLM-5.2 W4A4C8 (mxfp4)量化

``` bash
msmodelslim quant \
  --model_path ${MODEL_PATH} \
  --save_path ${SAVE_PATH} \
  --device npu \
  --device_id 0 1 2 3 4 5 6 7 \
  --model_type GLM-5.2 \
  --quant_type w4a4c8 \
  --trust_remote_code true \
  --tags vLLM-Ascend Atlas_350
```

- 其中`MODEL_PATH`为GLM-5.2模型的路径，`SAVE_PATH`为量化后的权重保存路径。
- 该一键量化命令匹配使用的量化配置文件为[glm_5_2_w4a4c8_mxfp4.yaml](../../lab_practice/glm_5_2/glm_5_2_w4a4c8_mxfp4.yaml)，可以在其中查看具体的量化策略。

### GLM-5.3 一键量化命令示例

#### GLM-5.3 W8A8量化

``` bash
msmodelslim quant \
  --model_path ${MODEL_PATH} \
  --save_path ${SAVE_PATH} \
  --device npu \
  --device_id 0 1 2 3 4 5 6 7 \
  --model_type GLM-5.3 \
  --quant_type w8a8 \
  --trust_remote_code true
```

- 其中`MODEL_PATH`为GLM-5.3模型的路径，`SAVE_PATH`为量化后的权重保存路径。
- 该一键量化命令匹配使用的量化配置文件为[glm_5_3_w8a8.yaml](../../lab_practice/glm_5_2/glm_5_3_w8a8.yaml)，可以在其中查看具体的量化策略。

#### GLM-5.3 W8A8 MXFP8量化

``` bash
msmodelslim quant \
  --model_path ${MODEL_PATH} \
  --save_path ${SAVE_PATH} \
  --device npu \
  --device_id 0 1 2 3 4 5 6 7 \
  --model_type GLM-5.3 \
  --quant_type w8a8 \
  --tags Atlas_350 \
  --trust_remote_code true
```

- 其中`MODEL_PATH`为GLM-5.3模型的路径，`SAVE_PATH`为量化后的权重保存路径。
- 该一键量化命令匹配使用的量化配置文件为[glm_5_3_w8a8_mxfp8.yaml](../../lab_practice/glm_5_2/glm_5_3_w8a8_mxfp8.yaml)，可以在其中查看具体的量化策略。

#### GLM-5.3 W8A8C8量化

``` bash
msmodelslim quant \
  --model_path ${MODEL_PATH} \
  --save_path ${SAVE_PATH} \
  --device npu \
  --device_id 0 1 2 3 4 5 6 7 \
  --model_type GLM-5.3 \
  --quant_type w8a8c8 \
  --trust_remote_code true
```

- 其中`MODEL_PATH`为GLM-5.3模型的路径，`SAVE_PATH`为量化后的权重保存路径。
- 该一键量化命令匹配使用的量化配置文件为[glm_5_3_w8a8c8.yaml](../../lab_practice/glm_5_2/glm_5_3_w8a8c8.yaml)，可以在其中查看具体的量化策略。

#### GLM-5.3 W8A8C8 MXFP8量化

``` bash
msmodelslim quant \
  --model_path ${MODEL_PATH} \
  --save_path ${SAVE_PATH} \
  --device npu \
  --device_id 0 1 2 3 4 5 6 7 \
  --model_type GLM-5.3 \
  --quant_type w8a8c8 \
  --tags Atlas_350 \
  --trust_remote_code true
```

- 其中`MODEL_PATH`为GLM-5.3模型的路径，`SAVE_PATH`为量化后的权重保存路径。
- 该一键量化命令匹配使用的量化配置文件为[glm_5_3_w8a8c8_mxfp8.yaml](../../lab_practice/glm_5_2/glm_5_3_w8a8c8_mxfp8.yaml)，可以在其中查看具体的量化策略。

#### GLM-5.3 W4A4C8 (mxfp4)量化

``` bash
msmodelslim quant \
  --model_path ${MODEL_PATH} \
  --save_path ${SAVE_PATH} \
  --device npu \
  --device_id 0 1 2 3 4 5 6 7 \
  --model_type GLM-5.3 \
  --quant_type w4a4c8 \
  --trust_remote_code true \
  --tags vLLM-Ascend Atlas_350
```

- 其中`MODEL_PATH`为GLM-5.3模型的路径，`SAVE_PATH`为量化后的权重保存路径。
- 该一键量化命令匹配使用的量化配置文件为[glm_5_3_w4a4c8_mxfp4.yaml](../../lab_practice/glm_5_2/glm_5_3_w4a4c8_mxfp4.yaml)，可以在其中查看具体的量化策略。

### GLM-5.3-Flash 一键量化命令示例

#### GLM-5.3-Flash W8A8量化

``` bash
msmodelslim quant \
  --model_path ${MODEL_PATH} \
  --save_path ${SAVE_PATH} \
  --device npu \
  --device_id 0 1 2 3 4 5 6 7 \
  --model_type GLM-5.3-Flash \
  --quant_type w8a8 \
  --trust_remote_code true
```

- 其中`MODEL_PATH`为GLM-5.3-Flash模型的路径，`SAVE_PATH`为量化后的权重保存路径。
- 该一键量化命令匹配使用的量化配置文件为[glm_5_next_w8a8.yaml](../../lab_practice/glm_5_next/glm_5_next_w8a8.yaml)，可以在其中查看具体的量化策略。
- 量化范围与 FP8 方案对齐：
  - MLP 主体线性层全量纳入 W8A8，路由 `mlp.gate` 保持浮点。
  - DSA/MLA 注意力层（第 3,7,11,15,19,23,27,31,35,39,43,45 层）的 `q_a_proj`、`q_b_proj`、`kv_a_proj_with_mqa`、`o_proj` 纳入 W8A8。
  - KDA（linear_attention）层的注意力投影保持原策略，不纳入本次 W8A8 量化范围。
- QuaRot、FlexSmoothQuant（`norm-linear`）、校准集 `mix_calib.jsonl` 与 AscendV1 保存格式保持不变。

**说明：** GLM-5.3-Flash 同样支持 W8A8C8 量化。由于 C8（KV Cache）由框架侧在部署时使能，精度损失相对较小，权重侧无需做额外弥补（如针对 KV Cache 的校准选层），因此在不需要选层的情况下，W8A8C8 与 W8A8 的量化方式一致，可直接复用上述同一份量化命令与配置文件；W8A8C8 的权重侧量化范围也与上述 W8A8 策略一致。

#### GLM-5.3-Flash W4A4量化

在 Ascend 950 上使用 `--quant_type w4a4` 会选中 [glm_5_next_w4a4_mxfp4.yaml](../../lab_practice/glm_5_next/glm_5_next_w4a4_mxfp4.yaml)。该配置对 MoE 路由专家使用 MXFP4，对共享专家、稠密 MLP 和选定的注意力投影使用 MXFP8，量化阶段不校准 KV Cache。如需 FP8 KV Cache，可在 vLLM-Ascend 推理时设置 `--kv-cache-dtype fp8`。

原来通过 `--config` 指定 `glm_5_next_w4a4c8_fp8.yaml` 的脚本，请将文件名更新为 `glm_5_next_w4a4_mxfp4.yaml`。

```bash
msmodelslim quant \
  --model_path "$MODEL_PATH" \
  --save_path "$SAVE_PATH" \
  --device npu --device_id 0 1 2 3 \
  --model_type GLM-5.3-Flash \
  --quant_type w4a4 \
  --trust_remote_code true
```

#### GLM-5.3-Flash W4A4C8 HiF8量化

该方案在Ascend 950上对MoE路由专家使用MXFP4，对共享专家、稠密MLP和选定的注意力投影使用MXFP8。主注意力的FA3 Q、K分别使用校准集的最小值和最大值计算每个张量的HiF8 scale，导出为AscendV1权重。[量化配置](../../lab_practice/glm_5_next/glm_5_next_w4a4c8_hif8.yaml)

将`MODEL_PATH`设为原始模型目录，`SAVE_PATH`设为量化权重输出目录。

```bash
msmodelslim quant \
  --model_path "$MODEL_PATH" \
  --save_path "$SAVE_PATH" \
  --device npu --device_id 0 1 2 3 \
  --model_type GLM-5.3-Flash \
  --quant_type w4a4c8 \
  --trust_remote_code true
```

采用vLLM-Ascend四卡张量并行推理，主注意力设置`--kv-cache-dtype hif8`，Indexer设置`--attention-config.indexer_kv_dtype fp8`。

#### GLM-5.3-Flash 浮点权重 转 MXFP8

针对发布的 GLM-5.3-Flash BF16、FP8 浮点权重，可使用离线权重转换命令将其重排为 MXFP8(W8A8_MXFP8) 格式并落盘为 AscendV1（FP8 权重会先经适配器转换为 BF16 再做重排）：

```bash
msmodelslim quant \
  --model_path ${MODEL_PATH} \
  --save_path ${SAVE_PATH} \
  --device npu \
  --device_id 0 1 2 3 4 5 6 7 \
  --config ${CONFIG_PATH}/glm_5_next_convert_mxfp8.yaml \
  --trust_remote_code true
```

- 其中`MODEL_PATH`为GLM-5.3-Flash模型的路径，`SAVE_PATH`为转换后的权重保存路径，`CONFIG_PATH`为 msModelSlim 安装目录下的 `lab_practice` 路径。
- 该命令匹配使用的转换配置文件为[glm_5_next_convert_mxfp8.yaml](../../lab_practice/glm_5_next/glm_5_next_convert_mxfp8.yaml)，可以在其中查看具体的转换策略。

**说明：** 转换得到的 MXFP8 权重同样支持 W8A8C8 部署。由于 C8（KV Cache）由框架侧在部署时使能，精度损失相对较小，权重侧无需做额外处理（如针对 KV Cache 的校准选层），因此 MXFP8 权重的 W8A8C8 与 W8A8 使用同一份转换命令与配置文件，可直接复用上述离线权重转换流程。

### GLM-5.4一键量化命令示例

#### GLM-5.4 W8A8量化

将`MODEL_PATH`设为GLM-5.4的原始权重目录，`SAVE_PATH`设为量化权重输出目录。支持直接加载MXFP8或BF16权重。使用MXFP8权重时，工具按层读取`.weight_scale_inv`并将权重还原为BF16，无需提前转换并保存完整的BF16模型。

以下示例使用8张NPU卡。多卡量化时，工具按专家编号将路由专家分配到各卡，路由专家总数须能被卡数整除。

```bash
msmodelslim quant \
  --model_type GLM-5.4 \
  --model_path "${MODEL_PATH}" \
  --save_path "${SAVE_PATH}" \
  --quant_type w8a8 \
  --device npu \
  --device_id 0 1 2 3 4 5 6 7 \
  --trust_remote_code false
```

量化配置见[glm_5_4_w8a8.yaml](../../lab_practice/glm_5_4/glm_5_4_w8a8.yaml)。
