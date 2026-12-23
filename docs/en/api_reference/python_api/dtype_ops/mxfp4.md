# mxfp4

## Description

Interfaces for MXFP4 symmetric quantization, dequantization, and parameter calculation. The block length is fixed at 32. The four types of operations take similar inputs: they share the blocking axis `axis`, and the quantization parameter is a block-level shared exponent.

## Function Prototype

```python
mxfp4_calc_qparam_sym(x, axis=-1)
mxfp4_quantize_sym(x, shared_exp_t, axis=-1, dtype=None, ste_clamp=True)
mxfp4_dequantize_sym(q, shared_exp_t, axis=-1)
mxfp4_quantize_dynamic_sym(x, axis=-1, dtype=None, ste_clamp=True)
```

## Parameter Description

| Parameter | Input/Return Value | Meaning | Usage Restriction |
| ------ | ------ | ------ | ------ |
| x | Input | Floating-point tensor to be quantized. | Required for `calc_qparam` / `quantize` / `quantize_dynamic`.<br>Data type: torch.Tensor.<br>Can be converted to float32. |
| q | Input | MXFP4 quantization grid. | Required for `dequantize`.<br>Data type: torch.Tensor. |
| shared_exp_t | Input | Block-level shared exponent. | Required for `quantize` / `dequantize`.<br>Data type: torch.Tensor.<br>uint8 E8M0 or float32, must be broadcastable to the blocked tensor. |
| axis | Input | Blocking axis, with a fixed block length of 32. | Optional.<br>Data type: int or list.<br>Default: -1. |
| dtype | Input | Storage type of the quantization grid. | Optional.<br>Data type: torch.dtype.<br>Default: None, meaning float32.<br>torch.int8 is commonly used for low-precision storage. Non-float32 cannot backpropagate. |
| ste_clamp | Input | Whether saturation uses STE. | Optional.<br>Only for `quantize` / `quantize_dynamic`.<br>Data type: bool.<br>Default: True, forward saturation and identity backward.<br>When False, the gradient at the saturation position is 0. |
| shared_exp | Return value | Block-level shared exponent. | `calc_qparam` returns uint8 E8M0.<br>`quantize` returns it as is.<br>`quantize_dynamic` returns it detached. |
| q | Return value | Quantization grid with the same shape as x. | Returned by `quantize` / `quantize_dynamic`.<br>Data type: determined by dtype, default float32. |
| x_hat | Return value | Dequantized floating-point tensor. | Returned by `dequantize`.<br>Data type: torch.Tensor, float32. |

## Example

```python
import torch
from msmodelslim.core.dtype_ops import (
    mxfp4_calc_qparam_sym,
    mxfp4_quantize_sym,
    mxfp4_dequantize_sym,
)

x = torch.randn(2, 32)
se = mxfp4_calc_qparam_sym(x, axis=-1)
q, se = mxfp4_quantize_sym(x, se, axis=-1)
x_hat = mxfp4_dequantize_sym(q, se, axis=-1)
```
