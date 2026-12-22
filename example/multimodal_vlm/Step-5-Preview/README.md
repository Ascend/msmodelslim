# Step-5-Preview 量化使用说明

## 模型介绍

Step-5-Preview 是面向多模态理解场景的视觉语言模型（Vision-Language Model）。msModelSlim 已为该模型内置量化适配器，用户通过 `--model_type Step-5-Preview` 即可一键完成量化，无需额外适配。

当前量化实践已在 vLLM-Ascend（Ascend 950 系列）上完成部署验证。

## 使用前准备

- 安装 msModelSlim 工具，详情请参见《[msModelSlim工具安装指南](../../../docs/zh/install_guide/install_guide.md)》。
- 请确保模型目录中的 `config.json` 完整有效（需包含 `text_config` 等字段），且模型可在原生精度下正常加载与推理。
- 针对 Step-5-Preview，transformers 版本需 `==5.19.0`：

  ```bash
  pip install "transformers==5.19.0"
  ```

## Step-5-Preview 模型当前已验证的量化方法

| 模型 | 原始浮点权重 | 量化方式 | 推理框架支持情况 | 量化命令 |
|------|-------------|---------|----------------|---------|
| Step-5-Preview | 待发布 | W4A4 MXFP4 量化（flex smoothquant + MoE experts） | vLLM Ascend（仅 Ascend 950 系列） | [W4A4 MXFP4 量化](#step-5-preview-w4a4-mxfp4-量化) |
| Step-5-Preview | 待发布 | W8A8 MXFP8 量化（MoE experts） | vLLM Ascend（仅 Ascend 950 系列） | [W8A8 MXFP8 量化](#step-5-preview-w8a8-mxfp8-量化) |

## 生成量化权重

### <span id="step-5-preview-w4a4-mxfp4-量化">Step-5-Preview W4A4 MXFP4 量化</span>

该模型的 W4A4 量化已集成至一键量化，示例参数详见文档《一键量化使用指南》中的"[参数列表](../../../docs/zh/api_reference/cli/msmodelslim_quant.md#3-参数列表)"章节。实践配置见[step_5_w4a4.yaml](../../../lab_practice/step_5_preview/step_5_w4a4.yaml)。

```shell
msmodelslim quant \
    --model_path /path/to/Step-5-Preview \
    --save_path /path/to/step_5_w4a4 \
    --device npu \
    --device_id 0 1 2 3 \
    --model_type Step-5-Preview \
    --quant_type w4a4 \
    --trust_remote_code true
```

### <span id="step-5-preview-w8a8-mxfp8-量化">Step-5-Preview W8A8 MXFP8 量化</span>

该模型的 W8A8 量化已集成至一键量化，示例参数详见文档《一键量化使用指南》中的"[参数列表](../../../docs/zh/api_reference/cli/msmodelslim_quant.md#3-参数列表)"章节。实践配置见[step_5_w8a8.yaml](../../../lab_practice/step_5_preview/step_5_w8a8.yaml)。

```shell
msmodelslim quant \
    --model_path /path/to/Step-5-Preview \
    --save_path /path/to/step_5_w8a8 \
    --device npu \
    --device_id 0 1 2 3 \
    --model_type Step-5-Preview \
    --quant_type w8a8 \
    --trust_remote_code true
```

## 附录

### 相关资源

- 《[multimodal_vlm_modelslim_v1 配置说明](../../../docs/zh/api_reference/config/quant/multimodal_vlm_modelslim_v1.md)》。
