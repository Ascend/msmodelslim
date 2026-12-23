<!--Metadata
title: "FAQ - Hardware Compatibility"
description: "Hardware compatibility FAQ; for Ascend hardware selection, driver and firmware matching, and operator compilation, see the guidance below, which also covers A3 SoC, 310P/300I operators and the BF16 limitation, and aclnn/kernel self-checks."
keywords: "hardware, compatibility, Ascend, 300I, 300T, A2, A3, 310P, BF16, operator compilation, aclnn, kernel, 950"
-->

# Hardware Compatibility FAQ

> This section collects frequently asked questions about Ascend hardware selection, driver and firmware matching, operator compilation, and hardware operators that are not supported.
>
> For the adaptation status of new platforms such as 950PR, refer to the [msModelSlim Installation Guide](../install_guide/install_guide.md) and the model support matrix.

For problems such as hardware that is outside the supported range, operator compilation failures, or unsupported hardware operators, see:

- [Traditional Quantization V0 User Guide](../user_guide/traditional_quantization_v0/README.md) — describes the quantization workflow and operator adaptation on previous-generation hardware.

For model deployment and the use of quantization artifacts, see [Mainstream Model Quantization Deployment](../user_guide/process_mainstream_model_deployment.md).

To add a new entry, append it at the end of the document in the order `1.`, `2.`, and keep the four-section structure "Symptom / Cause / Solution / Related Documents" (the subsection numbers within a section run from `x.1` to `x.4`).

## 1. Why does A3 report Unsupported soc version: Ascend910_9382?

### 1.1 Symptom

An error similar to the following is reported when a model is loaded or quantization is run:

```output
Unsupported soc version: Ascend910_9382
```

### 1.2 Cause

The current CANN or torch_npu version is too old to support the A3 (Ascend910_9382) SoC. This usually happens when an old image is reused or dependencies are mixed in the host environment.

### 1.3 Solution

1. Upgrade CANN and torch_npu according to the version compatibility requirements in the *Installation Guide*.
2. Prefer the official image that matches A3, and avoid mixing dependencies in the host environment.
3. After the upgrade, run `source set_env` and restart the process.

### 1.4 Related Documents

For hardware and software version compatibility requirements, see the [msModelSlim Installation Guide](../install_guide/install_guide.md).

## 2. Why does quantization on 310P/300I report DT_BFLOAT16 not implemented or an unsupported operator?

### 2.1 Symptom

The following errors are reported when quantization is run on 310P/300I:

```output
aclnnAmin ... DT_BFLOAT16 not implemented
InplaceIndexAdd ... not supported
```

### 2.2 Cause

310P/300I Duo does not support BF16 or some operators. The main quantization workflow of msModelSlim targets the 910 series; the 310 series only provides limited inference capability, and quantization accuracy is not guaranteed.

### 2.3 Solution

1. Complete quantization on A2/A3 and use the 310 side for inference only.
2. If the workload must run on 310P, switch to a precision supported by the hardware (for example, FP16) and re-evaluate the accuracy.
3. Ensure that the image matches the hardware model, and do not use operator packages built for 910.

### 2.4 Related Documents

- For hardware and version requirements, see the [msModelSlim Installation Guide](../install_guide/install_guide.md).
- For accuracy evaluation and tuning, see [Accuracy Tuning Methods](../user_guide/process_quantization_precision_tuning.md).

## 3. Why do aclnnCast failed, Parse dynamic kernel config fail, or aicore timeout occur?

### 3.1 Symptom

The following errors are reported when quantization or inference is run:

```output
aclnnCast failed
Parse dynamic kernel config fail
aicore timeout, retCode=0x25
```

### 3.2 Cause

The CANN kernel package, the image, and the hardware version do not match, or the driver or operator execution times out. The device may also be occupied, or the batch/seq size may be too large.

### 3.3 Solution

1. Use the officially released image and avoid mixing dependencies in the host environment.
2. Run `source set_env` and confirm that the CANN and torch_npu versions are compatible.
3. Check the device status and occupancy, reduce batch/seq, and retry.
4. If the problem persists, collect the complete traceback, the `npu-smi info` output, and the CANN version, and continue troubleshooting according to [FAQ - Runtime and Resources](./faq_runtime.md).

### 3.4 Related Documents

- For environment installation and version compatibility, see the [msModelSlim Installation Guide](../install_guide/install_guide.md).
- For runtime and resource problems, see [FAQ - Runtime and Resources](./faq_runtime.md).
