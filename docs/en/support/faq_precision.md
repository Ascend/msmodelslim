<!--Metadata
title: "FAQ - Accuracy and Tuning"
description: "Accuracy and tuning FAQ; covers quantization accuracy anomaly locating, auto tuning, and sensitive layer analysis."
keywords: "accuracy, tuning, sensitive layer, auto tuning, fallback, badcase, accuracy anomaly, VLM, multimodal, lm_head, visual, resampler"
-->

# Accuracy and Tuning FAQ

> This section collects frequently asked questions on topics such as quantization accuracy anomaly locating, auto tuning, and sensitive layer analysis.

For problems such as the quantization accuracy target not being met, an increase in bad cases, or failure to align with the floating-point output, see:

- [Accuracy Tuning Methods](../user_guide/process_quantization_precision_tuning.md)
- [Quantization Inference Accuracy Anomaly Locating](../user_guide/process_quantization_accuracy_anomaly_locating.md)

To add a new entry, append it at the end of the document in the order `1.`, `2.`, and keep the four-section structure "Symptom / Cause / Solution / Related Documents" (the subsection numbers within a section run from `x.1` to `x.4`).

## 1. Why does the accuracy of a VLM drop noticeably after quantization, and how do I check for sensitive layers?

### 1.1 Symptom

After a multimodal model (VLM) is quantized, the output is garbled or repetitive, or the evaluation metrics drop noticeably. You suspect that the vision tower, the resampler, or `lm_head` has been quantized by mistake.

### 1.2 Cause

Modules such as the vision encoder, the resampler, and `lm_head` of a VLM are more sensitive to quantization. Whether they are quantized depends on the `process` matching scope in the quantization configuration, so reusing a text-only model recipe tends to quantize these modules as well.

### 1.3 Solution

1. Check the `process` section of the quantization YAML and confirm whether `lm_head`, the visual/vision tower, and the resampler fall within the quantization matching scope.
2. Compare the floating-point and quantized outputs under the same settings, and rule out "false accuracy problems" caused by the tokenizer, the processor, or the deployment format.
3. Exclude or separately protect the sensitive layers, and then quantize again. For the specific fields, see the [Quantization Configuration API](../api_reference/config/quant/modelslim_v1.md) and the model example.
4. Change only one variable at a time and record the baseline. If the target is still not met, switch to auto tuning or sensitive layer analysis.

### 1.4 Related Documents

- For the accuracy tuning path, see [Accuracy Tuning Methods](../user_guide/process_quantization_precision_tuning.md).
- For the anomaly locating process, see [Quantization Inference Accuracy Anomaly Locating](../user_guide/process_quantization_accuracy_anomaly_locating.md).
- For the official recipes and baselines of a specific model, see `example/<family>/README.md` of that model.
