# Quantization Data Type Ops Usage Guide

## 1. Scope

This guide is intended for developers who need to perform data type level quantization, dequantization, or quantization parameter computation on a single floating-point tensor. When a quantization algorithm, a quantization mode, or a custom script needs to quantize a tensor to [INT8](term_int8.md), [INT4](term_int4.md), [FP8](term_fp8.md), [MXFP8](term_mxfp8.md), or [MXFP4](term_mxfp4.md), or restore it to floating point using existing parameters, call `msmodelslim.core.dtype_ops`. This package provides tensor-level quantization, dequantization, and parameter computation functions per data type, and it is not bound to linear layers, KVCache, or FA structures.

Applicable scenarios:

- Quantize weights or calibration activations offline to [INT8](term_int8.md), [INT4](term_int4.md), [FP8](term_fp8.md), [MXFP8](term_mxfp8.md), or [MXFP4](term_mxfp4.md);
- Dequantize at inference time using existing parameters, or compute the parameters dynamically online;
- Training-time fake quantization: output a float32 grid and backpropagate.

Not applicable to:

- Selecting a whole-layer quantization mode or writing a YAML recipe; use the [One-Click Quantization Usage Guide](../../user_guide/usage_one_click_quantization.md) and the corresponding mode entries instead;
- Storage packing (packing two 4-bit values into one byte); this layer does not perform pack / unpack.

For the type definitions, see the entries under [Quantization Data Types](README.md); for the formulas, see [Quantization and Dequantization](term_quantization.md). For the parameters of each interface, see the [Quantization Data Type Ops Python API](../../api_reference/python_api/dtype_ops.md).

## 2. Process Relationship and Prerequisites

**Upstream process**: enter this process when a quantization algorithm or mode implementation needs type-level quantization of a single tensor.

**Prerequisites**:

- msModelSlim matching the current repository is installed, and `import msmodelslim.core.dtype_ops` works;
- The target data type, granularity, and symmetry are determined, as is whether the tensor comes from weights, activations, or KVCache;
- The input tensor can be converted to float32 for computation.

**Follow-up operations**: pass the returned `q` and scale / offset / shared_exp to the upper-layer mode or the persistence logic.

## 3. Inputs and Deliverables

| Type | Name | Source or Save Location | Format or Constraint | Acceptance Method |
| --- | --- | --- | --- | --- |
| Input | Floating-point tensor to be quantized | Weights, activations, or KVCache | Can be analyzed and computed in float32 | The shape is known and reduction along the selected axis is possible |
| Input | Data type and granularity selection | Determined by the caller according to the deployment target | INT8/INT4 support per_tensor, per_channel, and per_group; FP8 supports only per_tensor/per_channel; MX uses a block length of 32 | Consistent with the target mode, see step 1 |
| Deliverable | Quantization grid and quantization parameters | Function return value | `q` is a float32 grid of the same shape by default; symmetric INT returns scale, asymmetric INT additionally returns offset; MX returns a uint8 E8M0 | Can be restored by the corresponding `dequantize`, and the parameters can be broadcast |
| Deliverable | Dequantized floating-point tensor | Output of calling `dequantize` | float32, with the same shape as the input | Has the same shape as the original tensor and can be used for subsequent computation or loss |

## 4. Process Overview

```mermaid
%%{init: {"flowchart": {"curve": "linear"}}}%%
flowchart TD
  A[Select the data type, granularity, and symmetry] --> C[Choose static or dynamic according to the scenario]
  C --- B[Optional: choose the output precision and backpropagation]
  C --> D[Static: compute the quantization parameters, then quantize]
  C --> E[Dynamic: compute the parameters online and quantize]
  D --> F[Perform dequantization]
  E --> F
```

- **Select the data type, granularity, and symmetry**: first decide the encoding family, then decide the granularity and symmetry in the function name.
- **Choose static or dynamic according to the scenario**: static and dynamic apply to activations. Use static with scales obtained from calibration; use dynamic with online statistics.
- **Choose the output precision and backpropagation (optional)**: the default is a float32 grid with STE saturation. Only change the calls and parameters here when the quantization parameters are to be trained or `q` is to be stored at low precision.
- **Compute the quantization parameters**: the static path calls the parameter computation function first; the dynamic path performs this inside the dynamic quantization function.
- **Perform quantization and dequantization**: obtain `q` and the parameters returned as-is, then restore `q` to float32 with the same set of quantization parameters.

## 5. Procedure

### Step 1: Select the Data Type, Granularity, and Symmetry

**Goal**: determine the function names to call and avoid a mismatch among the data type, the granularity, the symmetry, and the tensor axis.

**Operation**: import the module-level functions from `msmodelslim.core.dtype_ops`; they are named `{type}_{operation}_{granularity}_{symmetry}`. The operations are `calc_qparam`, `quantize`, `dequantize`, and `quantize_dynamic`. Symmetric functions end with `_sym` and asymmetric functions end with `_asym`. The module exports only functions, not classes.

| Granularity | Function Name Suffix | Extra Input Parameter | Applicable Types |
| --- | --- | --- | --- |
| per-tensor | `_per_tensor_sym` / `_per_tensor_asym` | No `axis` | INT8, INT4, FP8; FP8 has no `_asym` |
| per-channel (weights) / per-token (activations) | `_per_channel_sym` / `_per_channel_asym` | `axis` | The same set of formulas. Weights use the channel axis; activations are first reshaped to `(N, C)` and then traversed along the token rows. INT8, INT4, FP8; FP8 has no `_asym` |
| per-group | `_per_group_sym` / `_per_group_asym` | `axis`, `group_size` | INT8, INT4; the length of that dimension must be divisible by `group_size`, otherwise an error is reported |
| MX block | `_sym` (without `per_block`) | `axis=-1`, or `0`, or `[0, 1]` | MXFP8, MXFP4; padding is applied internally when the length is not a multiple of 32, and the result is trimmed back when restored |

On the same static path, `calc_qparam`, `quantize`, and `dequantize` must use the same granularity, and `axis` / `group_size` must stay consistent.

**Output**: a determined set of function names and granularity parameters.

### Step 2: Choose Static or Dynamic According to the Scenario

**Goal**: static and dynamic apply to activations. Static uses calibrated parameters; dynamic computes them on the spot inside the function.

**Operation**:

| Scenario | Call | Quantization Parameters |
| --- | --- | --- |
| Static activation | `calc_qparam` first, then `quantize` | Obtained from calibration and passed by the caller |
| Dynamic activation | `quantize_dynamic` | Computed on the spot |
| Inference dequantization | `dequantize` | Use the parameters returned at quantization time; `q` may be float32 or already converted to a lower precision |

Whether the quantization parameters are to be trained is not the difference between static and dynamic; see step 3.

**Output**: the same return values as in step 5.

### Step 3: Choose the Output Precision and Backpropagation (Optional)

This step can be skipped. When the quantization parameters are not trained and the weights are not stored at low precision, steps 4 and 5 are sufficient.

`dtype` and `ste_clamp` appear only in `quantize` / `quantize_dynamic`.

| Parameter or Call | Default | When to Use |
| --- | --- | --- |
| `detach` | Do not train: call `quantize_dynamic` on weights, which detaches internally by default | To train: use `calc_qparam` and `quantize` without `detach`, so that the scale enters the computation graph |
| `dtype` | `None`, that is, a float32 grid that can be backpropagated through | To train and backpropagate: omit it, or pass `torch.float32` explicitly. To store `q` at low precision: pass `torch.int8` for INT8 / INT4 / MXFP4, and the corresponding `float8` for FP8 / MXFP8. A non-float32 `q` cannot be backpropagated through |
| `ste_clamp` | `True`: the forward pass saturates and the backward pass is the identity, so the gradient at saturation is still 1 | Pass `False` only when the gradient at saturation should not exist. `round_ste` is always enabled and does not need to be passed |

```python
import torch
from msmodelslim.core.dtype_ops import (
    int8_calc_qparam_per_channel_sym, int8_quantize_per_channel_sym,
    int8_dequantize_per_channel_sym, int8_quantize_dynamic_per_channel_sym,
)

w = torch.randn(4, 8, requires_grad=True)

# Scenario 1: do not train the quantization parameters. Call dynamic on the weights; it detaches internally. Pass fp32 as dtype
q, scale = int8_quantize_dynamic_per_channel_sym(w, axis=0, dtype=torch.float32)
w_hat = int8_dequantize_per_channel_sym(q, scale, axis=0)

# Scenario 2: train the quantization parameters. Use calc_qparam and quantize without detach. Pass fp32 as dtype
scale = int8_calc_qparam_per_channel_sym(w, axis=0)
q, scale = int8_quantize_per_channel_sym(w, scale, axis=0, dtype=torch.float32)
w_hat = int8_dequantize_per_channel_sym(q, scale, axis=0)

# Scenario 3: train the quantization parameters but do not want a gradient at the saturated positions, so pass ste_clamp=False
q, scale = int8_quantize_per_channel_sym(
    w, scale, axis=0, dtype=torch.float32, ste_clamp=False
)
```

**Output**: a float32 grid can be used to call `backward` on the loss; a low-precision `q` is suitable only for saving or inference.

### Step 4: Compute Quantization Parameters

**Goal**: obtain a scale / offset / shared_exp that can be broadcast and persisted.

**Operation**:

- Symmetric INT8: `int8_calc_qparam_per_channel_sym` and the like, returning a float32 scale. The interval is forced to contain 0, and `scale = amax / 127`.
- Symmetric INT4: `int4_calc_qparam_per_group_sym` and the like, returning a float32 scale. The interval is forced to contain 0, and `scale = amax / 7`.
- Asymmetric INT: returns `(scale, offset)`, where `offset` is the integer zero_point.
- FP8: `fp8_calc_qparam_per_channel_sym(x, axis, fmt)`, with `scale = amax / max_norm`.
- MX: `mxfp8_calc_qparam_sym` / `mxfp4_calc_qparam_sym` return the persistable `uint8` E8M0 directly.

`fmt` appears only in FP8 / MXFP8 and is used to select the element encoding; it is not a storage type. The default is `"e4m3"` (upper bound 448), and `"e5m2"` (upper bound 57344) is optional. Any other string raises `ValueError`. INT8, INT4, and MXFP4 do not take `fmt`. `calc_qparam` and the subsequent `quantize` must be passed the same `fmt`.

```python
import torch
from msmodelslim.core.dtype_ops import (
    int8_calc_qparam_per_channel_sym,
    int4_calc_qparam_per_group_sym,
    fp8_calc_qparam_per_channel_sym,
    mxfp8_calc_qparam_sym,
    mxfp4_calc_qparam_sym,
)

w = torch.randn(4, 8)
x = torch.randn(2, 8)

scale = int8_calc_qparam_per_channel_sym(w, axis=0)
scale4 = int4_calc_qparam_per_group_sym(w, axis=-1, group_size=8)
scale_fp8 = fp8_calc_qparam_per_channel_sym(x, axis=-1, fmt="e4m3")
se_mx = mxfp8_calc_qparam_sym(x, axis=-1, fmt="e4m3")
se = mxfp4_calc_qparam_sym(w, axis=-1)
```

**Output**: a float32 scale (and an optional offset), or a `uint8` E8M0.

### Step 5: Perform Quantization and Dequantization

**Goal**: obtain a quantization grid with the same shape as the input, and restore it to float32.

**Operation**: when `dtype` is not passed, `q` is a float32 grid. Pass `dtype` when low-precision storage is needed: INT8 / INT4 / MXFP4 commonly use `torch.int8`, while FP8 / MXFP8 use the corresponding `float8`. All of them are element-wise conversions with no packing. A `q` that is not float32 cannot be backpropagated through. This step calls only quantization and dequantization; the quantization parameters come from step 4.

```python
import torch
from msmodelslim.core.dtype_ops import (
    int8_quantize_per_channel_sym, int8_dequantize_per_channel_sym,
    int4_quantize_per_group_sym, int4_dequantize_per_group_sym,
    fp8_quantize_per_channel_sym, fp8_dequantize_per_channel_sym,
    mxfp8_quantize_sym, mxfp8_dequantize_sym,
    mxfp4_quantize_sym, mxfp4_dequantize_sym,
)

q, scale = int8_quantize_per_channel_sym(w, scale, axis=0, dtype=torch.int8)
w_hat = int8_dequantize_per_channel_sym(q, scale, axis=0)

q4, scale4 = int4_quantize_per_group_sym(w, scale4, axis=-1, group_size=8, dtype=torch.int8)
w_hat4 = int4_dequantize_per_group_sym(q4, scale4, axis=-1, group_size=8)

q_fp8, scale_fp8 = fp8_quantize_per_channel_sym(
    x, scale_fp8, axis=-1, fmt="e4m3", dtype=torch.float8_e4m3fn
)
x_fp8 = fp8_dequantize_per_channel_sym(q_fp8, scale_fp8, axis=-1)

q_mx, se_mx = mxfp8_quantize_sym(x, se_mx, axis=-1, fmt="e4m3")
x_mx = mxfp8_dequantize_sym(q_mx, se_mx, axis=-1)

q_mx4, se = mxfp4_quantize_sym(w, se, axis=-1)
w_mx = mxfp4_dequantize_sym(q_mx4, se, axis=-1)
```

**Output**: `(q, scale)`, `(q, scale, offset)`, or `(q, shared_exp)`, plus the float32 restored tensor.

### Combined Call Example

Walk through one static path and one dynamic path in the order above. Keep the granularity, the symmetry, and `axis` consistent throughout.

```python
import torch
from msmodelslim.core.dtype_ops import (
    int8_calc_qparam_per_channel_sym,
    int8_quantize_per_channel_sym,
    int8_dequantize_per_channel_sym,
    int8_quantize_dynamic_per_channel_sym,
)

w = torch.randn(4, 8)
x = torch.randn(2, 8, requires_grad=True)

# Weight persistence: do not train the quantization parameters and store q as int8
scale = int8_calc_qparam_per_channel_sym(w, axis=0)
q, scale = int8_quantize_per_channel_sym(w, scale, axis=0, dtype=torch.int8)
w_hat = int8_dequantize_per_channel_sym(q, scale, axis=0)

# Dynamic activations: compute the scale online
q, scale = int8_quantize_dynamic_per_channel_sym(x, axis=-1, dtype=torch.float32)
y = int8_dequantize_per_channel_sym(q, scale, axis=-1)
y.sum().backward()
```

## 6. Acceptance Criteria

- `calc_qparam`, `quantize`, and `dequantize` on the same path use the same granularity and the same `fmt`.
- The `q` returned on the default path has the same shape as the input; the shape still does not change after a low-precision `dtype` is passed.
- The output of `dequantize` is float32 and has the same shape as the input.
- `per_group` fails when the length is not divisible; MX handles non-divisible lengths with internal padding.

## 7. Terminology

| Term | Brief Description | Link |
| --- | --- | --- |
| Quantization and Dequantization | scale, zero_point, static and dynamic, granularity | [Quantization and Dequantization](term_quantization.md) |
| INT8 | 8-bit signed integer affine | [INT8](term_int8.md) |
| INT4 | 4-bit signed integer affine | [INT4](term_int4.md) |
| FP8 | OCP OFP8 per-element floating point | [FP8](term_fp8.md) |
| MXFP8 | OCP MX 8-bit block-level format | [MXFP8](term_mxfp8.md) |
| MXFP4 | OCP MX 4-bit block-level format | [MXFP4](term_mxfp4.md) |
| Quantization Mode | Select the types above according to the object | [Quantization Modes](../quantization_schema/README.md) |

## 8. Related Documents

| API or Document | Brief Description | Link |
| --- | --- | --- |
| Quantization Data Type Ops Python API | Parameters of each interface in `msmodelslim.core.dtype_ops` | [Quantization Data Type Ops Python API](../../api_reference/python_api/dtype_ops.md) |
| Quantization Data Types | Standard definitions and entry index of each data type | [Quantization Data Types](README.md) |
| One-Click Quantization Usage Guide | The execution entry point for quantization tasks | [One-Click Quantization Usage Guide](../../user_guide/usage_one_click_quantization.md) |
