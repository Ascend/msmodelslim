# fp8_dequantize

## Description

FP8 symmetric dequantization. Uses the scale used at quantization time to restore the grid to float32. The granularity is distinguished by the function name suffix: `per_tensor`, `per_channel`.

## Function Prototype

```python
fp8_dequantize_per_tensor_sym(q, scale)
fp8_dequantize_per_channel_sym(q, scale, axis)
```

## Parameter Description

| Parameter Name | Input/Return Value | Meaning | Usage Restrictions |
| ------ | ------ | ------ | ------ |
| q | Input | FP8 quantized grid. | Required.<br>Data type: torch.Tensor.<br>Can be float32 or float8. |
| scale | Input | The scale used during quantization. | Required.<br>Data type: torch.Tensor, float32. |
| axis | Input | Quantization axis. | Required for `_per_channel_*`.<br>Not passed for `_per_tensor_*`.<br>Data type: int. |
| x_hat | Return value | Dequantized floating-point tensor. | Data type: torch.Tensor, float32.<br>Shape is the same as q. |

## Example

```python
import torch
from msmodelslim.core.dtype_ops import fp8_dequantize_per_channel_sym

q = torch.randn(2, 8)
scale = torch.tensor(0.1)
x_hat = fp8_dequantize_per_channel_sym(q, scale, axis=-1)
```
