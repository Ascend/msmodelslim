# Mistral-Large-4量化案例

本文档介绍Mistral-Large-4-1T-A52B模型在msModelSlim中的量化实践，说明W8A8C8与W4A4C8两种量化方案、使用前准备及量化权重生成命令。适用于使用msModelSlim完成该模型量化部署的开发者。

## 模型介绍

Mistral-Large-4-1T-A52B是面向多模态理解的大规模混合专家（MoE）模型，总参数约1T，每个token激活参数约52B。模型由Pixtral视觉塔（负责图像特征提取的视觉编码器）、多模态投影器（将视觉特征映射到语言塔表示空间的适配层）和语言塔组成；语言塔共72层，其中第0层为dense MLP，第1~71层为MoE（每层128个routed experts、top-4路由和1个shared expert）。

语言塔注意力采用MLA，并包含DSA indexer与YOCO跨层KV复用。msModelSlim当前适配器仅量化语言塔；视觉塔、多模态投影器、`lm_head`和`mtp_dspark.*`保持浮点。官方checkpoint以FP8 + UE8M0 128×128块缩放（block scale，即每128×128数据块共享一个FP8缩放因子）格式发布，适配器会在量化前按`.qscale_weight`将FP8权重反量化（Dequantization，即按缩放因子将低比特量化值还原为较高精度数值）为BF16。

## 使用前准备

- 安装msModelSlim，参见《[msModelSlim工具安装指南](../../../docs/zh/install_guide/install_guide.md)》。
- 安装支持Mistral-Large-4的transformers：

  ```shell
  pip install "transformers>=5.21.0.dev0"
  ```

- 准备完整的Hugging Face checkpoint，至少包含`config.json`、Tekken tokenizer相关文件以及全部`*.safetensors`权重分片。
- 官方FP8 checkpoint还必须包含`consolidated.safetensors.index.json`，并保留每个FP8权重对应的`.qscale_weight`。缺少索引或scale文件时，适配器会在反量化阶段报错。
- 两份实践配置均使用`mix_calib.jsonl`，默认从仓库的`lab_calib/`目录解析。当前适配器通过文本tokenization生成校准输入；如需替换校准集，可参考[校准数据路径配置](../../../docs/zh/knowledge_base/ptq/vlm/usage_vision_transformer_quantization.md#dataset---校准数据路径配置)。
- 模型规模较大，推荐使用多NPU量化，并预留足够的CPU内存和磁盘空间。多卡时可通过`--device_id`指定可见设备。

## 支持的量化方案

下表沿用两个实践YAML中`metadata.verified_tags`声明的验证场景。实际部署前仍需结合目标CANN、vLLM-Ascend版本和硬件环境完成精度与性能验证。

| 量化方案 | 量化策略 | 声明验证场景 | 实践配置 |
|----------|----------|--------------|----------|
| W8A8C8 | Attention、dense MLP、shared experts和routed experts使用MXFP8；DSA indexer Q/K与MLA KV latent使用FP8 per-token | vLLM-Ascend + Ascend_950；vLLM-Ascend + Atlas_350 | [mistral_large_4_w8a8c8.yaml](../../../lab_practice/mistral_large_4/mistral_large_4_w8a8c8.yaml) |
| W4A4C8 | routed experts使用MXFP4；Attention、dense MLP和shared experts使用MXFP8；DSA indexer Q/K与MLA KV latent使用FP8 per-token | vLLM-Ascend + Ascend_950；vLLM-Ascend + Atlas_350 | [mistral_large_4_w4a4c8.yaml](../../../lab_practice/mistral_large_4/mistral_large_4_w4a4c8.yaml) |

两份配置均启用KV Cache量化，并通过`ascendv1_saver`导出AscendV1格式权重。

## 生成量化权重

请将`${MODEL_PATH}`替换为原始checkpoint路径，将`${SAVE_PATH}`替换为量化权重保存路径。以下命令通过`--quant_type`自动匹配对应的最佳实践配置；`--config`与`--quant_type`互斥，不能同时传入。

### W4A4C8量化

```shell
msmodelslim quant \
    --model_path ${MODEL_PATH} \
    --save_path ${SAVE_PATH} \
    --model_type Mistral-Large-4-1T-A52B \
    --quant_type w4a4c8 \
    --device npu \
    --device_id 0 1 2 3 4 5 6 7
```

### W8A8C8量化

```shell
msmodelslim quant \
    --model_path ${MODEL_PATH} \
    --save_path ${SAVE_PATH} \
    --model_type Mistral-Large-4-1T-A52B \
    --quant_type w8a8c8 \
    --device npu \
    --device_id 0 1 2 3 4 5 6 7
```

## 注意事项

- 示例中的8张NPU仅用于说明`--device_id`的写法，请按实际资源调整。适配器按专家并行（Expert Parallelism，EP，将不同routed experts分布到不同设备）切分routed experts，进程world size必须整除128，例如1、2、4、8、16。
- 适配器已随msModelSlim注册，常规使用不需要传入`--trust_remote_code true`；仅当确认checkpoint自带的自定义Python代码可信时再开启。
- YAML中的`metadata.score: 90`是实践配置排序分数，不代表精度、吞吐或显存实测结论；当前仓库未随该适配器提供实机精度与性能指标。
