# Kimi-K3.1-Pro量化案例

## 模型介绍

[Kimi-K3.1-Pro](https://huggingface.co/moonshotai/Kimi-K3.1-Pro) 是月之暗面（Moonshot AI）发布的开放权重原生多模态Agent模型。它基于Kimi-K3经大规模联合强化学习后训练得到，支持100万token上下文，在编码、3D创作、金融研究、事实准确性等Agent能力上有显著提升。

msModelSlim当前适配器仅对 **语言侧Decoder** 做权重量化（含路由专家、共享专家与注意力投影等），视觉塔保持浮点；校准需同时覆盖image与text。官方权重部分模块以MXFP4压缩发布，加载时会先反量化为BF16再进入量化流程。

## 使用前准备

- 安装msModelSlim，参见《[msModelSlim工具安装指南](../../../docs/zh/install_guide/install_guide.md)》。
- 安装依赖：

```bash
pip install transformers==4.57.6 compressed-tensors==0.13.0
pip install -U fla-core
```

- 校准数据需同时包含image与text。
- 删除原始权重目录（`--model_path`指向）中`config.json`的`quantization_config`字段：
  <img src="img_k31.jpg" alt="img_k31.jpg" width="75%" />

## Kimi-K3.1-Pro模型当前已验证的量化方法

| 模型 | 原始权重 | 量化方式 | 推理框架 | 量化命令 |
|------|---------|---------|---------|---------|
| Kimi-K3.1-Pro | [Kimi-K3.1-Pro](https://huggingface.co/moonshotai/Kimi-K3.1-Pro) | W4A8（INT） | vLLM Ascend | [W4A8](#kimi-k3-1-w4a8-int) |
| Kimi-K3.1-Pro | [Kimi-K3.1-Pro](https://huggingface.co/moonshotai/Kimi-K3.1-Pro) | W4A8（MXFP） | vLLM Ascend | [W4A8 MXFP](#kimi-k3-1-w4a8-mxfp) |

> [!note]
>
> 单击量化命令列中的链接可跳转到对应命令。两套实践共用`--quant_type w4a8`；MXFP需同时指定`--tags`（如`Ascend_950`）以匹配对应`verified_tags`。

## 使用示例

请将`${model_path}`、`${save_path}`替换为实际路径。一键量化说明见《[一键量化使用指南](../../../docs/zh/user_guide/usage_one_click_quantization.md)》。

模型类型（`--model_type`）为`Kimi-K3.1-Pro`，与`config.ini`注册名一致。

### <span id="kimi-k3-1-w4a8-int">Kimi-K3.1-Pro W4A8（INT）量化</span>

推荐实践：[kimi_k3_1_w4a8.yaml](../../../lab_practice/kimi_k3_1/kimi_k3_1_w4a8.yaml)。

路由专家使用INT4权重量化，共享专家/注意力/Latent/dense MLP等使用INT8权重量化。

```shell
msmodelslim quant \
    --model_path ${model_path} \
    --save_path ${save_path} \
    --device npu \
    --device_id 0 1 2 3 4 5 6 7 \
    --model_type Kimi-K3.1-Pro \
    --quant_type w4a8 \
    --trust_remote_code true
```

### <span id="kimi-k3-1-w4a8-mxfp">Kimi-K3.1-Pro W4A8（MXFP）量化</span>

推荐实践：[kimi_k3_1_w4a8_mxfp.yaml](../../../lab_practice/kimi_k3_1/kimi_k3_1_w4a8_mxfp.yaml)。

路由专家使用MXFP4权重量化，共享专家/注意力/Latent/dense MLP等使用MXFP8权重量化。

```shell
msmodelslim quant \
    --model_path ${model_path} \
    --save_path ${save_path} \
    --device npu \
    --device_id 0 1 2 3 4 5 6 7 \
    --model_type Kimi-K3.1-Pro \
    --quant_type w4a8 \
    --tags vLLM-Ascend Ascend_950 \
    --trust_remote_code true
```
