# MiniMax-H3量化使用说明

## 模型介绍

[MiniMax-H3](https://github.com/MiniMax-AI/MiniMax-H3)是MiniMax（稀宇科技）发布的通用全模态生成模型。它能够统一理解由文本、图像、视频和音频组成的多模态上下文，并直接生成带原生32 kHz立体声音频的视频；官方给出生成分辨率最高2K、时长最高15秒，默认短边768像素。模型支持T2VA（文本到音视频）、FL2VA（首尾帧到音视频）和Ref2VA（参考图/视频/音频到音视频）等任务，官方称其在复杂多模态指令遵循方面表现突出。

模型由FL2VA/Ref2VA DiT、Video VAE、Audio VAE和Text Encoder等组件构成。其中DiT为33B参数的H3-Omni-Transformer，Text Encoder基于Qwen3-VL-32B。

msModelSlim以`MiniMax-H3`作为统一`model_type`，将FL2VA-DiT、Ref2VA-DiT、VideoVAE和AudioVAE作为独立expert逐组件量化，并在导出时映射回原生MiniMax-H3目录结构。

## 使用前准备

- 安装msModelSlim，参见《[msModelSlim工具安装指南](../../../docs/zh/install_guide/install_guide.md)》。
- 安装MiniMax-H3依赖：

```bash
pip install transformers==5.22.2
pip install diffusers==0.42.1
```

- 还需要安装 av 和 soundfile 依赖：

  ```bash
  pip install av==18.1.1 soundfile==0.13.1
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
| MiniMax-H3 | [MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) | INT W4A4 | vLLM-Ascend + Atlas_A3_Inference | [INT W4A4](#minimax-h3-int) |
| MiniMax-H3 | [MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) | MXFP W4A4F8 | vLLM-Ascend + Ascend_950 | [MXFP W4A4F8](#minimax-h3-mxfp) |

> [!note]
>
> 单击量化命令列中的链接可跳转到对应命令。MiniMax-H3默认推荐INT实践，可通过`--model_type MiniMax-H3`配合`--quant_type w4a4`自动匹配；MXFP实践使用`--quant_type w4a4f8`，需额外指定`--tags vLLM-Ascend Ascend_950`。也可通过`--config`显式指定分组件量化配置。

## 使用示例

请将`${MODEL_PATH}`、`${SAVE_PATH}`替换为实际路径。模型类型（`--model_type`）为`MiniMax-H3`，与`config.ini`注册名一致。

### <span id="minimax-h3-int">MiniMax-H3 INT W4A4量化</span>

推荐实践：[minimax_h3_w4a4_int_bundle.yaml](../../../lab_practice/minimax_h3/minimax_h3_w4a4_int_bundle.yaml)。

```shell
export MODEL_PATH=/path/to/MiniMax-H3
export SAVE_PATH=/path/to/MiniMax-H3-INT

msmodelslim quant \
    --model_path "${MODEL_PATH}" \
    --save_path "${SAVE_PATH}" \
    --device npu \
    --device_id 0 \
    --model_type MiniMax-H3 \
    --quant_type w4a4 \
    --trust_remote_code true
```

### <span id="minimax-h3-mxfp">MiniMax-H3 MXFP W4A4F8量化</span>

推荐实践：[minimax_h3_w4a4f8_mxfp_bundle.yaml](../../../lab_practice/minimax_h3/minimax_h3_w4a4f8_mxfp_bundle.yaml)。

```shell
export MODEL_PATH=/path/to/MiniMax-H3
export SAVE_PATH=/path/to/MiniMax-H3-MXFP

msmodelslim quant \
    --model_path "${MODEL_PATH}" \
    --save_path "${SAVE_PATH}" \
    --device npu \
    --device_id 0 \
    --model_type MiniMax-H3 \
    --quant_type w4a4f8 \
    --tags vLLM-Ascend Ascend_950 \
    --trust_remote_code true
```

> [!TIP]
>
> 量化前请确认`MODEL_PATH`下所有文件下载完整；量化过程会按FL2VA-DiT、Ref2VA-DiT、VideoVAE、AudioVAE的顺序执行，并在最后一个expert完成后统一导出原生目录结构。

## 量化产物

量化完成后，`SAVE_PATH`下会生成MiniMax-H3原生目录结构及量化描述文件。以下目录树仅呈现量化生成的文件，其他文件保持MiniMax-H3原生目录结构：

```text
${SAVE_PATH}/
├── FL2VA/
│   ├── transformer/
│   │   ├── quant_model_description.json        # FL2VA-DiT量化描述文件
│   │   ├── model-*.safetensors                 # FL2VA-DiT量化权重分片
│   │   ├── model.safetensors.index.json        # FL2VA-DiT量化权重分片索引
│   │   └── ...                                 # 其他原生文件
│   ├── video_vae/
│   │   ├── quant_model_description.json        # VideoVAE量化描述文件
│   │   ├── model-*.safetensors                 # VideoVAE量化权重分片
│   │   ├── model.safetensors.index.json        # VideoVAE量化权重分片索引
│   │   └── ...                                 # 其他原生文件
│   ├── audio_vae/
│   │   ├── quant_model_description.json        # AudioVAE量化描述文件
│   │   ├── model-*.safetensors                 # AudioVAE量化权重分片
│   │   ├── model.safetensors.index.json        # AudioVAE量化权重分片索引
│   │   └── ...                                 # 其他原生文件
│   └── ...                                     # 其他原生文件
├── Ref2VA/                                     # 目录结构与FL2VA一致...
│   ├── transformer/
│   │   └── ...
│   ├── video_vae/
│   │   └── ...
│   ├── audio_vae/
│   │   └── ...
│   └── ...
└── ...                                         # 其他原生文件
```

导出产物遵循AscendV1约定，目录与文件通用含义详见[AscendV1目录与文件说明](https://gitcode.com/Ascend/msmodelslim/blob/684323d3da7e3d498f5236e64fe81004c05425e9/docs/zh/knowledge_base/quantization_format/ascendv1/term_ascendv1.md#31-目录与文件说明)。

部署前请确认推理框架能够加载对应的量化描述和权重格式。

## 注意事项

- 校准样本和提示词请以`lab_calib/minimax_h3/`中的文件为准，不要使用与目标任务不匹配的输入替换。
- 当进程可用CPU核数超过128时，PyTorch内置OpenBLAS的预编译线程池可能溢出，量化过程中会出现`BLAS: bad memory unallocation!`。适配器会在依赖加载前默认设置`OPENBLAS_NUM_THREADS=128`和`OMP_NUM_THREADS=128`；如需调整，请在启动量化前修改这两个环境变量。
- INT方案和MXFP方案应使用不同的`SAVE_PATH`，避免量化产物混合。
- MXFP方案依赖目标硬件和推理框架支持MXFP4/MXFP8/FP8数据类型，部署前请确认推理侧数据类型与量化产物匹配。
- MiniMax-H3开放权重受地域和使用范围限制，分发或商用前请查阅官方模型卡和许可证。
