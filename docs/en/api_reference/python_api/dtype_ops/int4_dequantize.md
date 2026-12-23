# int4_dequantize

## Description

INT4 dequantization. The grid is restored to float32 using the parameters used during quantization. The granularity is distinguished by the function name suffix: `per_tensor`, `per_channel`, `per_group`.

## Function Prototype

```python
int4_dequantize_per_tensor_sym(q, scale)
int4_dequantize_per_channel_sym(q, scale, axis)
int4_dequantize_per_group_sym(q, scale, axis, group_size)
int4_dequantize_per_tensor_asym(q, scale, offset)
int4_dequantize_per_channel_asym(q, scale, offset, axis)
int4_dequantize_per_group_asym(q, scale, offset, axis, group_size)
```

## Parameter Description

| Parameter Name | Input/Return Value | Meaning | Usage Restrictions |
| ------ | ------ | ------ | ------ |
| q | Input | INT4 quantized grid. | Required.<br>Data type: torch.Tensor.<br>Can be float32 or torch.int8. |
| scale | Input | The scale used during quantization. | Required.<br>Data type: torch.Tensor, float32. |
| offset | Input | The zero-point used during quantization. | Required for `_asym`.<br>Data type: torch.Tensor.<br>Not passed for `_sym`. |
| axis | Input | Quantization axis. | Required for `_per_channel_*` and `_per_group_*`.<br>Not passed for `_per_tensor_*`.<br>Data type: int. |
| group_size | Input | Group size. | Required for `_per_group_*`.<br>Data type: int.<br>Must be consistent with the value used during quantization. |
| x_hat | Return value | Dequantized floating-point tensor. | Data type: torch.Tensor, float32.<br>Shape is consistent with q. |

## Example

```python
import torch
from msmodelslim.core.dtype_ops import int4_dequantize_per_channel_sym

q = torch.randint(-8, 8, (4, 8)).float()
scale = torch.tensor(0.1)
x_hat = int4_dequantize_per_channel_sym(q, scale, axis=0)
```
