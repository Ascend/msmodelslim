<!--Metadata
title: "FAQ - Deployment and Inference"
description: "Deployment and inference FAQ; for MindIE / vLLM-Ascend deployment problems, see *Mainstream Model Quantization Deployment Process Guide*. It also covers FP8/INT4 to BF16 and BF16 to MXFP8 weight conversion."
keywords: "deployment, inference, MindIE, vLLM-Ascend, go-live, weight conversion, FP8, INT4, BF16, MXFP8, AscendV1, convert"
-->

# Deployment and Inference FAQ

> This section collects frequently asked questions that arise during the deployment and inference of quantized models on inference engines such as MindIE and vLLM-Ascend.

If you have obtained quantized weights and need to deploy them in production, see:

- [Mainstream Model Quantization Deployment](../user_guide/process_mainstream_model_deployment.md)

To add a new entry, append it at the end of the document in the order `1.`, `2.`, and keep the four-section structure "Symptom / Cause / Solution / Related Documents" (the subsection numbers within a section run from `x.1` to `x.4`).

## 1. Why is there no runnable script or command when converting FP8/INT4 weights to BF16?

### 1.1 Symptom

After obtaining FP8 or INT4 packed weights, you want to convert them to BF16 for further quantization or deployment, but running `convert_fp8_to_bf16.py` directly offers no argument entry point or returns an error, and it is unclear which command to use.

### 1.2 Cause

The weight conversion entry point is `msmodelslim quant --config` with a `modelslim_convert` configuration. `example/*/convert_fp8_to_bf16.py` is a library/tool function, not a command-line entry point. The conversion tool detects the source format `FP8_BLOCK`, `INT4_PACKED`, or `FLOAT` from the checkpoint automatically.

### 1.3 Solution

1. Create a `modelslim_convert` configuration and set the linear layers to convert to `target: FLOAT`.
2. Reuse the ready-made examples first: `qwen3_8b_fp8_to_bf16.yaml` (FP8 to BF16) and `kimi_k2_5_int4_per_group_to_bf16.yaml` (INT4 to BF16).
3. Run the conversion:

   ```bash
   msmodelslim quant \
     --model_path "${MODEL_PATH}" \
     --save_path "${SAVE_PATH}" \
     --config "${CONFIG_PATH}"
   ```

4. The official DeepSeek FP8 weights can be used directly as quantization input without converting to BF16 first. If the model must be quantized several times, persist the BF16 weights first so that they can be reused.
5. After the conversion, verify `config.json`, the weight shards, and the scale fields. The scale field name may differ between models (for example, `.scale` or `.weight_scale_inv`); follow the conversion script of the corresponding model.

> If the target model or format is not listed in the *Weight Conversion Usage Guide* or in the model README, confirm the supported range first instead of applying another model's configuration directly.

### 1.4 Related Documents

- For conversion configurations, procedures, and examples, see the [Weight Conversion Usage Guide](../knowledge_base/ptq/convert/usage_weight_conversion.md).
- For quantization of the official DeepSeek FP8 weights and BF16 persistence, see the [DeepSeek Model Quantization Example](../../../example/DeepSeek/README.md).

## 2. Why is no MXFP8 artifact generated after converting BF16 weights?

### 2.1 Symptom

You expect W8A8 MXFP8 weights for Ascend deployment, but after running the ordinary quantization workflow, the artifact is not in MXFP8 format.

### 2.2 Cause

MXFP8 requires the target format `target: W8A8_MXFP8` to be specified explicitly and must be saved in the Ascend format. If neither the target format nor the save format is specified, the artifact does not become MXFP8 automatically. The supported range differs between models and entry points (`--config` / `--quant_type`), so confirm it against the corresponding document.

### 2.3 Solution

1. Use a `modelslim_convert` configuration and set the target linear layers to `target: W8A8_MXFP8`.
2. Set the save format to `save.type: ascend_v1`; see `qwen3_8b_bf16_to_mxfp8.yaml` for reference.
3. If the source weights are FP8, use `route: [FP8_BLOCK, FLOAT, W8A8_MXFP8]` to explicitly dequantize and then quantize, or let the tool choose the shortest path automatically.
4. After running `msmodelslim quant --config`, verify the format with `quant_model_description.json` in the artifact.

### 2.4 Related Documents

- For conversion configurations and examples, see the [Weight Conversion Usage Guide](../knowledge_base/ptq/convert/usage_weight_conversion.md).
- For the quantization entry point and the `--quant_type` supported range, see the [Model Quantization Usage Guide](../user_guide/usage_weight_quantization.md).
- For the MXFP8 concept and data format, see the [Quantization Mode Overview](../knowledge_base/quantization_schema/README.md) and [MXFP8 Data Format](../knowledge_base/dtype_ops/term_mxfp8.md).
- For format and engine matching on the deployment side, see [Mainstream Model Quantization Deployment](../user_guide/process_mainstream_model_deployment.md).
