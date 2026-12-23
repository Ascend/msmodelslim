# fp8_calc_qparam

## Description

Calculates FP8 symmetric quantization parameters and returns scale = amax / max_norm. The granularity is distinguished by the function name suffix: `per_tensor`, `per_channel`. There is no asymmetric interface.

## Function Prototype

```python
fp8_calc_qparam_per_tensor_sym(x, fmt="e4m3")
fp8_calc_qparam_per_channel_sym(x, axis, fmt="e4m3")
```

## Parameter Description

| Parameter Name | Input/Return Value | Meaning | Usage Restrictions |
| ------ | ------ | ------ | ------ |
| x | Input | Floating-point tensor to be quantized. | Required.<br>Data type: torch.Tensor.<br>Can be converted to float32. |
| axis | Input | Quantization axis. Each channel along this dimension has one scale. | Required for `_per_channel_*`.<br>Not passed for `_per_tensor_*`.<br>Data type: int. |
| fmt | Input | Element encoding. | Optional.<br>Data type: string.<br>Default e4m3 (upper bound 448). Optional e5m2 (upper bound 57344).<br>Only FP8 / MXFP8 interfaces have this parameter. Must be consistent with subsequent quantization. |
| scale | Return value | Symmetric quantization scale. | Data type: torch.Tensor, float32.<br>Formula: scale = amax / max_norm. |

## Example

```python
import torch
from msmodelslim.core.dtype_ops import fp8_calc_qparam_per_channel_sym

x = torch.randn(2, 8)
scale = fp8_calc_qparam_per_channel_sym(x, axis=-1, fmt="e4m3")
```
