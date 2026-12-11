# 量化数据类型 ops 使用流程指南

## 1. 适用范围

本指南面向需要对单个浮点张量做数据类型级量化、反量化或量化参数计算的开发者。当量化算法、量化模式或自定义脚本需要把张量量化到 [INT8](term_int8.md)、[INT4](term_int4.md)、[FP8](term_fp8.md)、[MXFP8](term_mxfp8.md) 或 [MXFP4](term_mxfp4.md)，或按已有参数还原为浮点时，调用 `msmodelslim.core.dtype_ops`。该包按数据类型提供张量级量化、反量化与参数计算函数，不绑定线性层、KVCache 或 FA 结构。

适用场景：

- 离线把权重或校准激活量化到 [INT8](term_int8.md)、[INT4](term_int4.md)、[FP8](term_fp8.md)、[MXFP8](term_mxfp8.md) 或 [MXFP4](term_mxfp4.md)；
- 推理时按已有参数反量化，或在线动态计算参数；
- 训练伪量化：输出 float32 网格并反传。

不适用于：

- 选择整层量化模式或编写 YAML 配方，请改走《[一键量化使用指南](../../user_guide/usage_one_click_quantization.md)》与对应模式词条；
- 存储打包（两个 4bit 打进一个字节），本层不做 pack / unpack。

类型定义见[量化数据类型](README.md)下各词条。公式见[量化与反量化](term_quantization.md)。各接口参数见《[量化数据类型 ops Python API](../../api_reference/python_api/dtype_ops.md)》。

## 2. 流程关系与前置条件

**上级流程**：在量化算法或模式实现中，需要对单个张量做类型级量化时进入本流程。

**前置条件**：

- 已安装与当前仓库匹配的 msModelSlim，并能 `import msmodelslim.core.dtype_ops`；
- 已确定目标数据类型、粒度、对称性，以及张量来自权重、激活还是 KVCache；
- 输入张量可转为 float32 参与计算。

**后续操作**：把返回的 `q` 与 scale / offset / shared_exp 交给上层模式或落盘逻辑。

## 3. 输入和交付件

| 类型 | 名称 | 来源或保存位置 | 格式或约束 | 验收方式 |
| --- | --- | --- | --- | --- |
| 输入 | 待量化浮点张量 | 权重、激活或 KVCache | 可在 float32 下统计与计算 | 形状已知，能沿选定轴归约 |
| 输入 | 数据类型与粒度选择 | 调用方根据部署目标确定 | INT8/INT4 可选 per_tensor、per_channel、per_group；FP8 仅 per_tensor/per_channel；MX 为块长 32 | 与目标模式一致，见步骤 1 |
| 交付件 | 量化网格与量化参数 | 函数返回值 | `q` 默认 float32 同形状网格；INT 对称返回 scale，非对称再加 offset；MX 返回 uint8 E8M0 | 能被对应 `dequantize` 还原，参数可广播 |
| 交付件 | 反量化浮点张量 | 调用 `dequantize` 的输出 | float32，形状与输入一致 | 与原张量同形状，可用于后续计算或损失 |

## 4. 流程总览

```mermaid
%%{init: {"flowchart": {"curve": "linear"}}}%%
flowchart TD
  A[选择数据类型、粒度与对称性] --> C[按场景选择静态或动态]
  C --- B[可选：选择输出精度与反传]
  C --> D[静态：计算量化参数后量化]
  C --> E[动态：在线计算参数并量化]
  D --> F[执行反量化]
  E --> F
```

- **选择数据类型、粒度与对称性**：先定编码家族，再定函数名里的粒度与对称性。
- **按场景选择静态或动态**：静态、动态针对激活。校准后用已有 scale 走静态；在线统计走动态。
- **选择输出精度与反传（可选）**：默认 float32 网格、饱和用 STE。量化参数要不要训练、`q` 要不要存低精度，才改这里的调用和参数。
- **计算量化参数**：静态路径先调用算参函数；动态路径由动态量化函数内部完成。
- **执行量化与反量化**：得到 `q` 与原样返回的参数，再用同一组量化参数把 `q` 还原为 float32。

## 5. 操作步骤

### 步骤 1：选择数据类型、粒度与对称性

**目标**：确定要调用的函数名，避免数据类型、粒度、对称性与张量轴不一致。

**操作**：从 `msmodelslim.core.dtype_ops` 导入模块级函数，命名为 `{类型}_{操作}_{粒度}_{对称性}`。操作是 `calc_qparam`、`quantize`、`dequantize`、`quantize_dynamic`。对称函数以 `_sym` 结尾，非对称函数以 `_asym` 结尾。模块只导出函数，不导出类。

| 粒度 | 函数名后缀 | 额外入参 | 适用类型 |
| --- | --- | --- | --- |
| per-tensor | `_per_tensor_sym` / `_per_tensor_asym` | 无 `axis` | INT8、INT4、FP8；FP8 无 `_asym` |
| per-channel（权重）/ per-token（激活） | `_per_channel_sym` / `_per_channel_asym` | `axis` | 同一套公式。权重沿通道轴；激活先 reshape 成 `(N, C)` 再沿 token 行。INT8、INT4、FP8；FP8 无 `_asym` |
| per-group | `_per_group_sym` / `_per_group_asym` | `axis`，`group_size` | INT8、INT4；该维长度须能被`group_size`整除，否则报错 |
| MX 块 | `_sym`（不带 `per_block`） | `axis=-1`，或 `0`，或 `[0, 1]` | MXFP8、MXFP4；不是 32 的倍数时内部 pad，还原时裁回 |

同一条静态路径上，`calc_qparam`、`quantize`、`dequantize` 必须用同一粒度，`axis` / `group_size` 保持一致。

**输出**：一组确定的函数名与粒度参数。

### 步骤 2：按场景选择静态或动态

**目标**：静态、动态针对激活。静态用校准好的参数；动态在函数内当场统计。

**操作**：

| 场景 | 调用 | 量化参数 |
| --- | --- | --- |
| 激活静态 | 先 `calc_qparam` 再 `quantize` | 校准得到，调用方传入 |
| 激活动态 | `quantize_dynamic` | 当场计算 |
| 推理反量化 | `dequantize` | 使用量化时返回的参数；`q` 可以是 float32 或已转换的低精度 |

量化参数要不要训练，不是静态和动态的区别，见步骤 3。

**输出**：与步骤 5 相同的返回值。

### 步骤 3：选择输出精度与反传（可选）

本步骤可以跳过。不训练量化参数、也不把权重存成低精度时，用后续步骤4、5即可。

`dtype`、`ste_clamp` 只出现在 `quantize` / `quantize_dynamic`。

| 参数或调用 | 默认 | 什么时候用 |
| --- | --- | --- |
| `detach` | 不训练:对权重调 `quantize_dynamic`，内部默认 `detach` | 要训练：走 `calc_qparam` 和 `quantize`，不要 `detach`，让 scale 进计算图。 |
| `dtype` | `None`，即 float32 网格，可以反传 | 训练要反传：不传，或显式 `torch.float32`。要把 `q` 存成低精度：INT8 / INT4 / MXFP4 传 `torch.int8`；FP8 / MXFP8 传对应 `float8`。非 float32 不能反传。 |
| `ste_clamp` | `True`：前向饱和、反向恒等，饱和位置梯度仍为 1 | 只有不希望饱和位置还有梯度时才传 `False`。`round_ste` 始终开启，不用传。 |

```python
import torch
from msmodelslim.core.dtype_ops import (
    int8_calc_qparam_per_channel_sym, int8_quantize_per_channel_sym,
    int8_dequantize_per_channel_sym, int8_quantize_dynamic_per_channel_sym,
)

w = torch.randn(4, 8, requires_grad=True)

# 场景 1：不训练量化参数。对权重调 dynamic 即可，内部已 detach。dtype传fp32。
q, scale = int8_quantize_dynamic_per_channel_sym(w, axis=0, dtype=torch.float32)
w_hat = int8_dequantize_per_channel_sym(q, scale, axis=0)

# 场景 2：要训练量化参数。走 calc_qparam 和 quantize，不要 detach。dtype传fp32。
scale = int8_calc_qparam_per_channel_sym(w, axis=0)
q, scale = int8_quantize_per_channel_sym(w, scale, axis=0, dtype=torch.float32)
w_hat = int8_dequantize_per_channel_sym(q, scale, axis=0)

# 场景 3：训练量化参数，但不希望饱和位置还有梯度。才传 ste_clamp=False。
q, scale = int8_quantize_per_channel_sym(
    w, scale, axis=0, dtype=torch.float32, ste_clamp=False
)
```

**输出**：float32 网格可对损失 `backward`；低精度 `q` 只适合保存或推理。

### 步骤 4：计算量化参数

**目标**：得到可广播、可落盘的 scale / offset / shared_exp。

**操作**：

- INT8 对称：`int8_calc_qparam_per_channel_sym` 等，返回 float32 scale。区间强制包含 0，`scale = amax / 127`。
- INT4 对称：`int4_calc_qparam_per_group_sym` 等，返回 float32 scale。区间强制包含 0，`scale = amax / 7`。
- INT 非对称：返回 `(scale, offset)`，`offset` 为整数 zero-point。
- FP8：`fp8_calc_qparam_per_channel_sym(x, axis, fmt)`，`scale = amax / max_norm`。
- MX：`mxfp8_calc_qparam_sym` / `mxfp4_calc_qparam_sym` 直接返回可落盘的 `uint8` E8M0。

`fmt` 只出现在 FP8 / MXFP8，用来选元素编码，不是存储类型。默认 `"e4m3"`（上界 448），可选 `"e5m2"`（上界 57344）。其它字符串会报 `ValueError`。INT8、INT4、MXFP4 不传 `fmt`。`calc_qparam` 与后续 `quantize` 必须传同一个 `fmt`。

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

**输出**：float32 scale（及可选 offset），或 `uint8` E8M0。

### 步骤 5：执行量化与反量化

**目标**：得到与输入同形状的量化网格，并能还原为 float32。

**操作**：默认不传 `dtype` 时，`q` 是 float32 网格。需要低精度存储时再传 `dtype`：INT8 / INT4 / MXFP4 常用 `torch.int8`；FP8 / MXFP8 用对应 `float8`。都是逐元素转换，不打包。非 float32 的 `q` 不能反传。本步骤只调用量化与反量化；量化参数来自步骤 4。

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

**输出**：`(q, scale)` 或 `(q, scale, offset)` 或 `(q, shared_exp)`，以及 float32 还原张量。

### 联合调用示例

按上面的顺序走完一条静态路径和一条动态路径。粒度、对称性、`axis` 全程保持一致。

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

# 权重落盘：不训练量化参数，把 q 存成 int8
scale = int8_calc_qparam_per_channel_sym(w, axis=0)
q, scale = int8_quantize_per_channel_sym(w, scale, axis=0, dtype=torch.int8)
w_hat = int8_dequantize_per_channel_sym(q, scale, axis=0)

# 激活动态：在线统计 scale
q, scale = int8_quantize_dynamic_per_channel_sym(x, axis=-1, dtype=torch.float32)
y = int8_dequantize_per_channel_sym(q, scale, axis=-1)
y.sum().backward()
```

## 6. 验收条件

- 同一条路径上的 `calc_qparam`、`quantize`、`dequantize` 使用同一粒度与同一 `fmt`。
- 默认路径返回的 `q` 与输入同形状；传入低精度 `dtype` 后形状仍不变。
- `dequantize` 输出为 float32，形状与输入一致。
- `per_group` 在不能整除时失败；MX 在不能整除时由内部 pad 处理。

## 7. 术语

| 术语 | 简述 | 链接 |
| --- | --- | --- |
| 量化与反量化 | scale、zero_point、静态与动态、粒度 | [量化与反量化](term_quantization.md) |
| INT8 | 8位有符号整数仿射 | [INT8](term_int8.md) |
| INT4 | 4位有符号整数仿射 | [INT4](term_int4.md) |
| FP8 | OCP OFP8 逐元素浮点 | [FP8](term_fp8.md) |
| MXFP8 | OCP MX 8bit 块级格式 | [MXFP8](term_mxfp8.md) |
| MXFP4 | OCP MX 4bit 块级格式 | [MXFP4](term_mxfp4.md) |
| 量化模式 | 按对象选用上述类型 | [量化模式](../quantization_schema/README.md) |

## 8. 相关文档

| 接口或文档 | 简述 | 链接 |
| --- | --- | --- |
| 量化数据类型 ops Python API | `msmodelslim.core.dtype_ops` 各接口的参数说明 | 《[量化数据类型 ops Python API](../../api_reference/python_api/dtype_ops.md)》 |
| 量化数据类型 | 各量化数据类型的标准定义与词条索引 | [量化数据类型](README.md) |
| 一键量化使用指南 | 量化任务的执行入口 | 《[一键量化使用指南](../../user_guide/usage_one_click_quantization.md)》 |
