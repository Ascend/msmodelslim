# fp8_quantize

## Description

FP8 symmetric static quantization. The input already has a scale, and the function returns a quantization grid of the same shape as x while returning the scale as-is. The granularity is distinguished by the function name suffix: `per_tensor`, `per_channel`. There is no asymmetric interface.

## Function Prototype

```python
fp8_quantize_per_tensor_sym(x, scale, fmt="e4m3", dtype=None, ste_clamp=True)
fp8_quantize_per_channel_sym(x, scale, axis, fmt="e4m3", dtype=None, ste_clamp=True)
```

## Parameter Description

| Parameter Name | Input/Return Value | Meaning | Usage Restriction |
| ------ | ------ | ------ | ------ |
| x | input | Floating-point tensor to be quantized. | Required.<br>Data type: torch.Tensor.<br>Can be converted to float32. |
| scale | input | Quantization scale. | Required.<br>Data type: torch.Tensor, float32.<br>Must be broadcastable to x. |
| axis | input | Quantization axis. | Required for `_per_channel_*`.<br>Not passed for `_per_tensor_*`.<br>Data type: int. |
| fmt | input | Element encoding. | Optional.<br>Data type: string.<br>Default e4m3 (upper bound 448). Optional e5m2 (upper bound 57344).<br>Must be consistent with parameter calculation. |
| dtype | input | Storage type of the quantization grid. | Optional.<br>Data type: torch.dtype.<br>Default None, meaning float32.<br>For low precision, pass torch.float8_e4m3fn or torch.float8_e5m2 according to fmt. Non-float32 cannot be back-propagated. |
| ste_clamp | input | Whether saturation uses STE. | Optional.<br>Data type: bool.<br>Default True: forward saturation, backward identity.<br>When False, the gradient at the saturation position is 0. |
| q | return value | Quantization grid of the same shape as x. | Data type: determined by dtype, default float32. |
| scale | return value | Quantization scale, returned as-is. | Data type: torch.Tensor, float32. |

## Example

```python
import torch
from msmodelslim.core.dtype_ops import fp8_quantize_per_channel_sym

x = torch.randn(2, 8)
scale = torch.tensor(0.1)
q, scale = fp8_quantize_per_channel_sym(x, scale, axis=-1, fmt="e4m3")
```
