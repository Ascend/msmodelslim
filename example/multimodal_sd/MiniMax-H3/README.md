# MiniMax-H3 分组件量化

MiniMax-H3 的[实验配置](../../../lab_practice/minimax_h3/minimax_h3_w4a4f4_w8a8f8_mxfp_bundle.yaml)按组件选择量化策略，使用 AscendV1 导出权重。

| 组件 | 线性层量化策略 | 注意力量化 |
| --- | --- | --- |
| FL2VA、Ref2VA | 指定的 Transformer 块使用 W8A8 MXFP8，其余匹配块使用 W4A4 MXFP4，均跳过 `*.adaln_proj.linear` | 配置未启用 |
| Video VAE | 解码器第 0–5 块使用 W8A8 MXFP8，第 6–35 块使用 W4A4 MXFP4 | 解码器各块的 attention 使用 FP8 E4M3 per-token |
| Audio VAE | 匹配的线性层使用 W4A4 MXFP4 | `pre_block.attn` 使用 FP8 E4M3 per-token |

## 1. 运行示例

1. 准备昇腾 NPU 环境，安装 `transformers==4.57.1` 和包含 MiniMax-H3 modular pipeline 的 `diffusers>=0.42.1`。
2. 将 `MODEL_PATH` 设为同时包含 `transformer/`、`transformer_ref/`、`vae/` 和 `audio_vae/` 的模型目录，将 `SAVE_PATH` 设为量化输出目录。配置使用仓内的[图像、音频、视频和文本校准样本](../../../lab_calib/minimax_h3/README.md)。
3. 在仓库根目录执行以下命令。

```bash
msmodelslim quant --model_type MiniMax-H3 --model_path "${MODEL_PATH}" --save_path "${SAVE_PATH}" --device npu \
    --config lab_practice/minimax_h3/minimax_h3_w4a4f4_w8a8f8_mxfp_bundle.yaml
```
