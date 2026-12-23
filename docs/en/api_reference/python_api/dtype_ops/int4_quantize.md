# int4_quantize

## Description

INT4 static quantization. The input already contains quantization parameters. The function returns a quantization grid of the same shape as x and returns the quantization parameters as-is. The granularity is distinguished by the function name suffix: `per_tensor`, `per_channel`, and `per_group`.

## Function Prototype

```python
int4_quantize_per_tensor_sym(x, scale, dtype=None, ste_clamp=True)
int4_quantize_per_channel_sym(x, scale, axis, dtype=None, ste_clamp=True)
int4_quantize_per_group_sym(x, scale, axis, group_size, dtype=None, ste_clamp=True)
int4_quantize_per_tensor_asym(x, scale, offset, dtype=None, ste_clamp=True)
int4_quantize_per_channel_asym(x, scale, offset, axis, dtype=None, ste_clamp=True)
int4_quantize_per_group_asym(x, scale, offset, axis, group_size, dtype=None, ste_clamp=True)
```

## Parameter Description

| Parameter Name | Input/Return Value | Meaning | Usage Restrictions |
| ------ | ------ | ------ | ------ |
| x | input | Floating-point tensor to be quantized. | Required.<br>Data type: torch.Tensor.<br>Convertible to float32. |
| scale | input | Quantization scale. | Required.<br>Data type: torch.Tensor, float32.<br>Must be broadcastable to x. |
| offset | input | Integer zero-point. | Required for `_asym`.<br>Data type: torch.Tensor.<br>Not passed for `_sym`. |
| axis | input | Quantization axis. | Required for `_per_channel_*` and `_per_group_*`.<br>Not passed for `_per_tensor_*`.<br>Data type: int. |
| group_size | input | Group size. | Required for `_per_group_*`.<br>Data type: int.<br>The length of the axis dimension must be divisible by group_size. |
| dtype | input | Storage type of the quantization grid. | Optional.<br>Data type: torch.dtype.<br>Default None, meaning float32.<br>torch.int8 is commonly used for low-precision storage. Non-float32 does not support backpropagation. |
| ste_clamp | input | Whether saturation uses STE. | Optional.<br>Data type: bool.<br>Default True: forward saturation, identity backward.<br>When False, the gradient at the saturation position is 0. |
| q | return value | Quantization grid of the same shape as x. | Data type: determined by dtype, default float32. |
| scale | return value | Quantization scale, returned as-is. | Data type: torch.Tensor, float32. |
| offset | return value | Quantization offset, returned as-is. | Returned only for `_asym`.<br>Data type: torch.Tensor. |

## Example

```python
import torch
from msmodelslim.core.dtype_ops import int4_quantize_per_channel_sym

x = torch.randn(4, 8)
scale = torch.tensor(0.1)
q, scale = int4_quantize_per_channel_sym(x, scale, axis=0, dtype=torch.int8)
```
