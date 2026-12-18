# Qwen-Image-2.1量化使用说明

## Qwen-Image-2.1模型介绍

[Qwen-Image-2.1](https://github.com/QwenLM/Qwen-Image-2.1)是阿里巴巴通义千问团队的图像生成模型，同时支持文生图与图生图。权重根目录按组件拆分：

- `transformer/`：DiT，类名为`QwenImage21Transformer2DModel`，单专家
- `text_encoder/`：文本编码器，对应`Qwen3-VL-8B-Instruct`
- `vae/`：VAE

DiT与Text encoder使用不同的模型适配器和最佳实践，需要分别量化。`--model_type Qwen-Image-2.1`只会在`lab_practice/qwen_image_2_1/`中命中`verified_model_types`含`Qwen-Image-2.1`的DiT配置，不会选中Text encoder配置。

## 使用前准备

- 安装msModelSlim工具，详情请参见《[msModelSlim工具安装指南](../../../docs/zh/install_guide/install_guide.md)》。
- 浮点推理环境与依赖请参考[MindIE-SD Qwen-Image-2.1推理说明](https://gitcode.com/Ascend/MindIE-SD/blob/dev/examples/qwen-image-2.1/infer.md)，量化前请先保证浮点推理可以跑通。
- DiT依赖`diffusers >= 0.42.0`，且需能导入`QwenImage21Transformer2DModel`。若使用源码树中的diffusers，将其加入`PYTHONPATH`，例如`export PYTHONPATH=/path/to/diffusers:$PYTHONPATH`。
- Text encoder走`qwen3_vl`适配器，依赖`transformers==4.57.1`。
- 单卡量化。DiT逐层处理，请在单卡显存不低于64G的环境下执行。

## 支持的模型版本与量化策略

| 组件 | 模型版本 | 量化方案 | 一键匹配 | 量化命令 |
|------|----------|----------|----------|----------|
| **DiT** | Qwen-Image-2.1 | W8A8F8（MXFP8） | ✅ `--quant_type w8a8f8` | [DiT W8A8F8](#qwen-image-21-dit-w8a8f8) |
| **Text encoder** | Qwen3-VL-8B-Instruct | W8A8（MXFP8） | 需`--config`指定 | [Text encoder W8A8](#qwen-image-21-text-encoder-w8a8) |

**说明：**

- ✅ 表示该方案可由`--model_type Qwen-Image-2.1`与对应`--quant_type`自动匹配到最佳实践。
- DiT实践协议为`multimodal_sd_modelslim_v1`，保存器为`mindie_format_saver`。已验证环境标签为MindIE SD + Ascend_950。
- Text encoder实践协议为`multimodal_vlm_modelslim_v1`，保存器为`ascendv1_saver`。
- 当前DiT适配器只支持data-free量化。配置里`dump_config.enable_dump`必须为`false`。

## 量化命令

### <span id="qwen-image-21-dit-w8a8f8">DiT W8A8F8</span>

权重与激活均为per-block、对称、MinMax的MXFP8。实践标签`fa_quant: true`，因此一键量化类型是`w8a8f8`。`--quant_type w8a8`匹配不到这份配置。F8由推理引擎侧执行动态量化，量化配置不需要再对FA做额外处理，因此`process`只有`linear_quant`，不包含`fa3_quant`处理器。

`--model_path`传包含`transformer/`的权重根目录。

#### 方式一：使用quant_type一键量化

```bash
msmodelslim quant \
    --model_path /path/to/Qwen-Image-2.1 \
    --save_path /path/to/qwen_image_2_1_dit_w8a8 \
    --device npu \
    --model_type Qwen-Image-2.1 \
    --quant_type w8a8f8 \
    --trust_remote_code true
```

#### 方式二：使用`--config`指定配置文件

```bash
msmodelslim quant \
    --model_path /path/to/Qwen-Image-2.1 \
    --save_path /path/to/qwen_image_2_1_dit_w8a8 \
    --device npu \
    --model_type Qwen-Image-2.1 \
    --config lab_practice/qwen_image_2_1/qwen_image_2_1_dit_w8a8_mxfp8.yaml \
    --trust_remote_code true
```

配置文件：[qwen_image_2_1_dit_w8a8_mxfp8.yaml](../../../lab_practice/qwen_image_2_1/qwen_image_2_1_dit_w8a8_mxfp8.yaml)。

### <span id="qwen-image-21-text-encoder-w8a8">Text encoder W8A8</span>

对除`model.visual.*`与`lm_head`以外的线性层做per-block、对称、MinMax的MXFP8 W8A8。`--model_path`传权重根目录下的`text_encoder/`，`--model_type`为`Qwen3-VL-8B-Instruct`，并且必须带`--config`。

```bash
msmodelslim quant \
    --model_path /path/to/Qwen-Image-2.1/text_encoder \
    --save_path /path/to/qwen_image_2_1_text_encoder_w8a8 \
    --device npu \
    --model_type Qwen3-VL-8B-Instruct \
    --config lab_practice/qwen_image_2_1/qwen_image_2_1_text_encoder_w8a8_mxfp8.yaml \
    --trust_remote_code true
```

配置文件：[qwen_image_2_1_text_encoder_w8a8_mxfp8.yaml](../../../lab_practice/qwen_image_2_1/qwen_image_2_1_text_encoder_w8a8_mxfp8.yaml)。

### 参数说明

一键量化参数说明见《msmodelslim quant命令行API文档》中[参数列表](../../../docs/zh/api_reference/cli/msmodelslim_quant.md#3-参数列表)章节。

| 参数 | 含义 | 是否可选 | 说明 |
|------|------|----------|------|
| model_path | 浮点权重目录 | 必选 | DiT：含`transformer/config.json`的根目录。Text encoder：`text_encoder/`目录 |
| save_path | 量化权重保存路径 | 必选 | 字符串 |
| device | 量化设备 | 可选 | `npu`或`cpu` |
| model_type | 模型名称 | 必选 | DiT为`Qwen-Image-2.1`；Text encoder为`Qwen3-VL-8B-Instruct`。大小写敏感 |
| quant_type | 量化类型 | 与config二选一 | DiT W8A8F8使用`w8a8f8` |
| config | 配置文件路径 | 与quant_type二选一 | yaml。Text encoder必须指定 |
| trust_remote_code | 是否信任自定义代码 | 可选 | 布尔值，默认false。仅在权重带自定义代码且来源可信时设为true |

## 配置文件说明

### DiT

可以参考[qwen_image_2_1_dit_w8a8_mxfp8.yaml](../../../lab_practice/qwen_image_2_1/qwen_image_2_1_dit_w8a8_mxfp8.yaml)。

- **metadata.label**：`w_bit` / `a_bit`为8，`fa_quant: true`，对应`--quant_type w8a8f8`。
- **process.linear_quant**：量化transformer blocks中的线性层。
- **dataset**：`qwen_image_2_1`，校准文本见[lab_calib/qwen_image_2_1/index.jsonl](../../../lab_calib/qwen_image_2_1/index.jsonl)。`enable_dump: false`时不会加载这些样本。
- **save**：`mindie_format_saver`，`part_file_size: 0`表示不分片。
- **multimodal_sd_config.dump_config.enable_dump**：保持`false`。
- **multimodal_sd_config.inference_config**：`height`、`width`、`num_inference_steps`必须大于0。

### Text encoder

可以参考[qwen_image_2_1_text_encoder_w8a8_mxfp8.yaml](../../../lab_practice/qwen_image_2_1/qwen_image_2_1_text_encoder_w8a8_mxfp8.yaml)。

- **apiversion**：`multimodal_vlm_modelslim_v1`。
- **include / exclude**：`*`，并排除`model.visual.*`与`lm_head`。
- **save**：`ascendv1_saver`。
- **dataset**：`calibImages`，`default_text`为`Describe this image in detail.`

协议说明见《[multimodal_sd_modelslim_v1配置说明](../../../docs/zh/api_reference/config/quant/multimodal_sd_modelslim_v1.md)》与《[multimodal_vlm_modelslim_v1配置说明](../../../docs/zh/api_reference/config/quant/multimodal_vlm_modelslim_v1.md)》。

## FAQ

**现象：`--model_type Qwen-Image-2.1`没有量化Text encoder。**

这是当前匹配规则。DiT与Text encoder分两次执行。Text encoder使用本节的独立命令，`--model_path`指向`text_encoder/`。

**现象：导入失败，提示找不到`QwenImage21Transformer2DModel`。**

安装或指定`diffusers >= 0.42.0`，并确认浮点推理使用的是同一份diffusers。

**现象：开启`enable_dump: true`后报`ToDoError`。**

Qwen-Image-2.1的DiT适配器只实现data-free量化。将`dump_config.enable_dump`设为`false`。

## 附录

- [Qwen-Image](https://github.com/QwenLM/Qwen-Image)
- 《[multimodal_sd_modelslim_v1配置说明](../../../docs/zh/api_reference/config/quant/multimodal_sd_modelslim_v1.md)》
- 《[multimodal_vlm_modelslim_v1配置说明](../../../docs/zh/api_reference/config/quant/multimodal_vlm_modelslim_v1.md)》
- 《[多卡量化并行](../../../docs/zh/knowledge_base/parallel/README.md)》
