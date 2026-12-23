# int4_quantize_dynamic

## Description

INT4 dynamic quantization. The quantization parameters are computed inside the function and `detach`ed, and then quantization is performed. The granularity is distinguished by the function name suffix: `per_tensor`, `per_channel`, and `per_group`.

## Function Prototype

```python
int4_quantize_dynamic_per_tensor_sym(x, dtype=None, ste_clamp=True)
int4_quantize_dynamic_per_channel_sym(x, axis, dtype=None, ste_clamp=True)
int4_quantize_dynamic_per_group_sym(x, axis, group_size, dtype=None, ste_clamp=True)
int4_quantize_dynamic_per_tensor_asym(x, dtype=None, ste_clamp=True)
int4_quantize_dynamic_per_channel_asym(x, axis, dtype=None, ste_clamp=True)
int4_quantize_dynamic_per_group_asym(x, axis, group_size, dtype=None, ste_clamp=True)
```

## Parameter Description

| Parameter Name | Input/Return Value | Meaning | Usage Restrictions |
| ------ | ------ | ------ | ------ |
| x | Input | The floating-point tensor to be quantized. | Required.<br>Data type: torch.Tensor.<br>Convertible to float32. |
| axis | Input | The quantization axis. | Required for `_per_channel_*` and `_per_group_*`.<br>Not passed for `_per_tensor_*`.<br>Data type: int. |
| group_size | Input | The group size. | Required for `_per_group_*`.<br>Data type: int.<br>The length of the axis dimension must be divisible by group_size. |
| dtype | Input | The storage type of the quantization grid. | Optional.<br>Data type: torch.dtype.<br>Default None, meaning float32.<br>torch.int8 is commonly used for low-precision storage. Non-float32 does not support backpropagation. |
| ste_clamp | Input | Whether saturation uses STE. | Optional.<br>Data type: bool.<br>Default True: forward saturation, backward identity.<br>When False, the gradient at the saturation position is 0. |
| q | Return value | The quantization grid with the same shape as x. | Data type: determined by dtype, default float32. |
| scale | Return value | The quantization scale, already detached. | Data type: torch.Tensor, float32. |
| offset | Return value | The quantization offset, already detached. | Returned only for `_asym`.<br>Data type: torch.Tensor. |

## Calling Example

```python
import torch
from msmodelslim.core.dtype_ops import int4_quantize_dynamic_per_channel_sym

x = torch.randn(4, 8)
q, scale = int4_quantize_dynamic_per_channel_sym(x, axis=0)
```
