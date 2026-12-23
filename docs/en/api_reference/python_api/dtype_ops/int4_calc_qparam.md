# int4_calc_qparam

## Function Description

Calculates INT4 quantization parameters. The symmetric interface returns scale, and the asymmetric interface returns (scale, offset). The granularity is distinguished by the function name suffix: `per_tensor`, `per_channel`, `per_group`.

## Function Prototype

```python
int4_calc_qparam_per_tensor_sym(x)
int4_calc_qparam_per_channel_sym(x, axis)
int4_calc_qparam_per_group_sym(x, axis, group_size)
int4_calc_qparam_per_tensor_asym(x)
int4_calc_qparam_per_channel_asym(x, axis)
int4_calc_qparam_per_group_asym(x, axis, group_size)
```

## Parameter Description

| Parameter Name | Input/Return Value | Meaning | Usage Restrictions |
| ------ | ------ | ------ | ------ |
| x | Input | Floating-point tensor to be quantized. | Required.<br>Data type: torch.Tensor.<br>Can be converted to float32. |
| axis | Input | Quantization axis. | Required for `_per_channel_*` and `_per_group_*`.<br>Not passed for `_per_tensor_*`.<br>Data type: int. |
| group_size | Input | Group size. | Required for `_per_group_*`.<br>Data type: int.<br>The length of the axis dimension must be divisible by group_size. |
| scale | Return value | Quantization scale. | Data type: torch.Tensor, float32.<br>Symmetric: scale = amax / 7.<br>Asymmetric: scale = (xmax - xmin) / 15.<br>The interval must include 0. |
| offset | Return value | Integer zero-point. | Returned only by `_asym`.<br>Data type: torch.Tensor.<br>Formula: offset = round(-xmin / scale) + (-8). |

## Example

```python
import torch
from msmodelslim.core.dtype_ops import (
    int4_calc_qparam_per_channel_sym,
    int4_calc_qparam_per_group_asym,
)

x = torch.randn(4, 8)
scale = int4_calc_qparam_per_channel_sym(x, axis=0)
scale, offset = int4_calc_qparam_per_group_asym(x, axis=-1, group_size=4)
```
