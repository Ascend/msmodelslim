# MiniMax-H3量化使用说明

## 模型介绍

[MiniMax-H3](https://github.com/MiniMax-AI/MiniMax-H3)是MiniMax（稀宇科技）发布的通用全模态生成模型。它能够统一理解由文本、图像、视频和音频组成的多模态上下文，并直接生成带原生32 kHz立体声音频的视频；官方给出生成分辨率最高2K、时长最高15秒，默认短边768像素。模型支持T2VA（文本到音视频）、FL2VA（首尾帧到音视频）和Ref2VA（参考图/视频/音频到音视频）等任务，官方称其在复杂多模态指令遵循方面表现突出。

模型由FL2VA/Ref2VA DiT、Video VAE、Audio VAE和Text Encoder等组件构成。其中DiT为33B参数的H3-Omni-Transformer，Text Encoder基于Qwen3-VL-32B。

msModelSlim以`MiniMax-H3`作为统一`model_type`，将FL2VA、Ref2VA、Video VAE和Audio VAE作为独立expert逐组件量化，并在导出时映射回原生MiniMax-H3目录结构。当前最佳实践不量化Text Encoder，该组件保持浮点。

## 使用前准备

- 安装msModelSlim，参见《[msModelSlim工具安装指南](../../../docs/zh/install_guide/install_guide.md)》。
- 安装MiniMax-H3依赖：

```bash
pip install transformers==4.57.1
pip install -U "diffusers>=0.42.1"
```

- 准备同时包含以下组件目录的模型路径，并将该路径设置为`MODEL_PATH`：

```text
${MODEL_PATH}/
├── transformer/
├── transformer_ref/
├── vae/
└── audio_vae/
```

- 校准数据使用仓内样本，说明见《[MiniMax-H3 calibration sample](../../../lab_calib/minimax_h3/README.md)》。配置会读取`minimax_h3/index.jsonl`，其中包含文本、图像、音频和视频输入；DiT校准输入按`256x256`、`22`帧、`20`步生成。

## MiniMax-H3模型当前已验证的量化方法

| 模型 | 原始权重 | 量化方式 | 推理框架/验证场景 | 量化命令 |
|------|---------|---------|------------------|---------|
| MiniMax-H3 | [MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) | INT W4A4/W8A8 | vLLM-Ascend + Atlas_A3_Inference | [INT W4A4/W8A8](#minimax-h3-int) |
| MiniMax-H3 | [MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) | MXFP W4A4/W8A8 | vLLM-Ascend + Ascend_950 | [MXFP W4A4/W8A8](#minimax-h3-mxfp) |

> [!note]
>
> 单击量化命令列中的链接可跳转到对应命令。MiniMax-H3当前需通过`--config`指定分组件量化配置；两套配置均已声明`verified_tags`，用于最佳实践检索和场景匹配。

## 使用示例

请将`${MODEL_PATH}`、`${SAVE_PATH}`替换为实际路径。模型类型（`--model_type`）为`MiniMax-H3`，与`config.ini`注册名一致。

### <span id="minimax-h3-int">MiniMax-H3 INT W4A4/W8A8量化</span>

推荐实践：[minimax_h3_w4a4f4_w8a8f8_int_bundle.yaml](../../../lab_practice/minimax_h3/minimax_h3_w4a4f4_w8a8f8_int_bundle.yaml)。

FL2VA、Video VAE、Audio VAE使用W8A8；Ref2VA的`transformer_blocks.13-17`使用W4A4，其余匹配块使用W8A8；Text Encoder保持浮点。

```shell
export MODEL_PATH=/path/to/MiniMax-H3
export SAVE_PATH=/path/to/MiniMax-H3-INT

msmodelslim quant \
    --model_path "${MODEL_PATH}" \
    --save_path "${SAVE_PATH}" \
    --device npu \
    --device_id 0 \
    --model_type MiniMax-H3 \
    --config lab_practice/minimax_h3/minimax_h3_w4a4f4_w8a8f8_int_bundle.yaml \
    --trust_remote_code true
```

### <span id="minimax-h3-mxfp">MiniMax-H3 MXFP W4A4/W8A8量化</span>

推荐实践：[minimax_h3_w4a4f4_w8a8f8_mxfp_bundle.yaml](../../../lab_practice/minimax_h3/minimax_h3_w4a4f4_w8a8f8_mxfp_bundle.yaml)。

FL2VA、Ref2VA的指定块使用W8A8 MXFP8，其余匹配块使用W4A4 MXFP4；Video VAE解码器和Audio VAE使用MXFP4/MXFP8混合方案，attention使用FP8 E4M3 per-token；Text Encoder保持浮点。

```shell
export MODEL_PATH=/path/to/MiniMax-H3
export SAVE_PATH=/path/to/MiniMax-H3-MXFP

msmodelslim quant \
    --model_path "${MODEL_PATH}" \
    --save_path "${SAVE_PATH}" \
    --device npu \
    --device_id 0 \
    --model_type MiniMax-H3 \
    --config lab_practice/minimax_h3/minimax_h3_w4a4f4_w8a8f8_mxfp_bundle.yaml \
    --trust_remote_code true
```

> [!TIP]
>
> 量化前请确认`MODEL_PATH`下四类组件目录完整；量化过程会按FL2VA、Ref2VA、Video VAE、Audio VAE的顺序执行，并在最后一个expert完成后统一导出原生目录结构。

## 分组件量化策略

### INT W4A4/W8A8方案

| 组件 | 量化策略 |
| --- | --- |
| FL2VA | `transformer_blocks.1-49`使用W8A8；启用FlexSmoothQuant（`non-fusion`）；跳过`transformer_blocks.0`和`*.adaln_proj.linear` |
| Ref2VA | `transformer_blocks.1-12`、`18-49`使用W8A8；`transformer_blocks.13-17`使用W4A4；`ff.net.2`回退W8A8；跳过`transformer_blocks.0`和`*.adaln_proj.linear` |
| Video VAE | 启用QuaRot（`block_size=64`、`max_tp_size=4`）和FlexSmoothQuant（`norm-linear`）；`decoder.transformer_blocks.0-35`使用W8A8 |
| Audio VAE | 全部线性层使用W8A8 |
| Text Encoder | 保持浮点，不参与量化 |

### MXFP W4A4/W8A8方案

| 组件 | 量化策略 |
| --- | --- |
| FL2VA、Ref2VA | 指定的Transformer块使用W8A8 MXFP8，其余匹配块使用W4A4 MXFP4，均跳过`*.adaln_proj.linear`；attention使用FP8 E4M3 per-token量化 |
| Video VAE | 解码器第0–10、25–35块使用W8A8 MXFP8，第11–24块使用W4A4 MXFP4；解码器各块的attention使用FP8 E4M3 per-token |
| Audio VAE | 匹配的线性层使用W4A4 MXFP4；`pre_block.attn`使用FP8 E4M3 per-token |
| Text Encoder | 保持浮点，不参与量化 |

> [!NOTE]
>
> MXFP方案依赖目标硬件和推理框架支持MXFP4/MXFP8/FP8数据类型。部署前请确认推理侧数据类型与量化产物匹配。

## 量化产物

量化完成后，`SAVE_PATH`下会生成MiniMax-H3原生目录结构及量化描述文件，主要包括：

- FL2VA的DiT量化权重；
- Ref2VA的DiT量化权重；
- Video VAE和Audio VAE量化权重；
- 各组件对应的量化描述YAML。

部署前请确认推理框架能够加载对应的量化描述和权重格式。

## 注意事项

- 校准样本和提示词请以`lab_calib/minimax_h3/`中的文件为准，不要使用与目标任务不匹配的输入替换。
- INT方案和MXFP方案应使用不同的`SAVE_PATH`，避免量化产物混合。
- MiniMax-H3开放权重受地域和使用范围限制，分发或商用前请查阅官方模型卡和许可证。
