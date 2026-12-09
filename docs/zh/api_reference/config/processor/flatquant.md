<!-- generated-by: tools.config_docgen ; class: msmodelslim.core.quantization_algorithm.flat_quant.flat_quant.FlatQuantProcessorConfig -->
> **自动生成文档，请勿手工修改。**
>
> 本页由 `tools.config_docgen` 根据源码注解生成。
> 修改字段描述、类概述或校验逻辑后，请重新生成并提交生成稿。

# flatquant 配置说明

## 1. 配置概述

FlatQuant处理器配置：定义量化训练参数、策略、混合精度等

| 项目 | 内容 |
|------|------|
| 配置类 | `FlatQuantProcessorConfig` |
| 源码 | [flat_quant.py](../../../../../msmodelslim/core/quantization_algorithm/flat_quant/flat_quant.py) |

## 2. 参数列表

<h3 id="2-1-flatquant">2.1 FlatQuantProcessorConfig</h3>

| 字段路径 | 类型 | 必选/可选 | 默认值 | 取值范围或格式 | 含义 | 引用配置 |
|----------|------|-----------|--------|----------------|------|----------|
| `type` | `string` | 可选 | `flatquant` | `flatquant` | 处理器类型标识，固定为 'flatquant' | 无 |
| `include` | `list[string]` | 可选 | `['*']` | 列表元素：字符串长度 ≤ 200 | 包含的模块名称 | 无 |
| `exclude` | `list[string]` | 可选 | `[]` | 列表元素：字符串长度 ≤ 200 | 排除的模块名称 | 无 |
| `strategies` | `list[object]` | 可选 | `[]` | — | 量化策略配置列表 | 本页 <a href="#2-2-flatquant-quant-strategy-config">§2.2</a> |
| `seed` | `int` | 可选 | `0` | — | 随机种子，用于复现结果 | 无 |
| `diag_relu` | `bool` | 可选 | `true` | — | 是否启用 diag_relu 激活函数实现变换矩阵 | 无 |
| `amp_dtype` | `string` | 可选 | `bfloat16` | — | 混合精度类型，用于加速训练 | 无 |
| `a_bits` | `int` | 可选 | `4` | — | 校准训练时激活量化的位宽（如 4bit） | 无 |
| `a_groupsize` | `int` | 可选 | `-1` | — | 校准训练时激活量化的组大小（-1 表示按张量分组） | 无 |
| `a_asym` | `bool` | 可选 | `false` | — | 校准训练时激活量化是否为非对称量化 | 无 |
| `a_per_tensor` | `bool` | 可选 | `false` | — | 校准训练时激活量化是否按张量进行（而非按通道） | 无 |
| `w_bits` | `int` | 可选 | `4` | — | 校准训练时权重量化的位宽（如 4bit） | 无 |
| `w_groupsize` | `int` | 可选 | `-1` | — | 校准训练时权重量化的组大小（-1 表示按张量分组） | 无 |
| `w_asym` | `bool` | 可选 | `false` | — | 校准训练时权重量化是否为非对称量化 | 无 |
| `epochs` | `int` | 可选 | `10` | — | 校准训练的总轮数 | 无 |
| `nsamples` | `int / null` | 可选 | `null` | — | 用于校准的样本数量 | 无 |
| `cali_bsz` | `int` | 可选 | `4` | — | 校准阶段的批次大小 | 无 |
| `flat_lr` | `float` | 可选 | `0.001` | — | FlatQuant 量化训练的学习率 | 无 |
| `add_diag` | `bool` | 可选 | `true` | — | 是否启用对角缩放矩阵，用于全局缩放 | 无 |
| `lwc` | `bool` | 可选 | `true` | — | 是否启用权重校准（训练权重量化参数） | 无 |
| `lac` | `bool` | 可选 | `true` | — | 是否启用激活校准（训练激活量化参数） | 无 |
| `diag_init` | `string` | 可选 | `one_style` | — | 对角缩放矩阵的初始化方式,支持sq_style以及one_style | 无 |
| `diag_alpha` | `float` | 可选 | `0.3` | — | 对角线缩放参数，控制缩放强度 | 无 |
| `warmup` | `bool` | 可选 | `true` | — | 是否启用训练预热机制，提升稳定性 | 无 |
| `deactive_amp` | `bool` | 可选 | `true` | — | 是否禁用混合精度训练（用于调试） | 无 |
| `tran_type` | `string` | 可选 | `svd` | — | 变换矩阵实现方式：svd 表示基于 SVD 分解 | 无 |

**配置约束**

- 校验逻辑：带 `init=False` 的内部字段不允许在 YAML 中显式赋值；如果赋值则抛出错误。

<h3 id="2-2-flatquant-quant-strategy-config">2.2 QuantStrategyConfig</h3>

量化策略配置：定义量化参数、包含/排除模块规则

| 字段路径 | 类型 | 必选/可选 | 默认值 | 取值范围或格式 | 含义 | 引用配置 |
|----------|------|-----------|--------|----------------|------|----------|
| `qconfig` | `object` | 必选 | 无 | — | 量化配置参数 | 本页 <a href="#2-2-1-linear-qconfig">§2.2.1</a> |
| `include` | `list[string]` | 可选 | `['*']` | 列表元素：字符串长度 ≤ 200 | 要包含的模块名称（支持通配符 *） | 无 |
| `exclude` | `list[string]` | 可选 | `[]` | 列表元素：字符串长度 ≤ 200 | 要排除的模块名称（优先于 include） | 无 |

**配置约束**

- 无。

<h4 id="2-2-1-linear-qconfig">2.2.1 LinearQConfig</h4>

线性层（Linear）的量化配置，含激活与权重两路量化。

| 字段路径 | 类型 | 必选/可选 | 默认值 | 取值范围或格式 | 含义 | 引用配置 |
|----------|------|-----------|--------|----------------|------|----------|
| `act` | `object` | 可选 | `{'dtype': 'float', 'scope': 'per_tensor', 'symmetric': True, 'method': 'none'}` | — | 激活值的量化配置。由激活量化器实现，`method` 支持 `minmax`、`histogram`、`none`；`scope` 支持 `per_tensor`、`per_token`、`per_channel` 等；激活 `per_channel` 仅支持 `int8`、`fp8_e4m3`、`mxfp8` 配合 `method=minmax`。默认 `float`（不量化激活），仅对权重做量化。 | 本页 <a href="#2-2-2-qconfig">§2.2.2</a> |
| `weight` | `object` | 必选 | 无 | — | 权重的量化配置，必选。由权重量化器实现，`method` 支持 `minmax`、`mse_round`、`ssz`、`gptq` 等；`scope` 支持 `per_channel`、`per_group`、`per_block` 等，不支持 `per_tensor`/`per_token`。 | 本页 <a href="#2-2-2-qconfig">§2.2.2</a> |

**配置约束**

- 无。

<h4 id="2-2-2-qconfig">2.2.2 QConfig</h4>

描述单个张量（权重或激活）的量化方式。

- `QConfig` 是量化配置的公共组成单元，字段直接内联在所属配置下（如 `LinearQConfig.qconfig.act` / `qconfig.weight`、AWQ 的 `weight_qconfig`）。
- `scope` 不是所有张量共享的自由组合项，必须与字段所属的张量角色一致；本类仅说明激活和权重的通用粒度，其他张量角色的候选范围由所属处理器配置页补充说明。
- `dtype`、`scope` 与 `symmetric` 共同组成量化方案（scheme），`method` 在该方案下选择参数估计算法；四者与 `ext` 的可用组合由所属量化器或处理器实现决定。

| 字段路径 | 类型 | 必选/可选 | 默认值 | 取值范围或格式 | 含义 | 引用配置 |
|----------|------|-----------|--------|----------------|------|----------|
| `dtype` | `string` | 必选 | 无 | `float`、`int8`、`int4`、`mxfp8`、`mxfp4`、`hif4`、`fp8_e4m3`、`fp4_e2m1`、`hif8` | 量化数据类型，如 `int8`、`int4`、`mxfp8`、`mxfp4`、`fp8_e4m3`；`float` 表示该张量不量化。 | 无 |
| `scope` | `string` | 必选 | 无 | `per_tensor`、`per_channel`、`per_group`、`per_block`、`per_token`、`pd_mix`、`per_head`、`dual_scale`、`per_channel_neg_offset` | 量化粒度，即 scale/zero_point 的计算范围。 | 无 |
| `symmetric` | `bool` | 必选 | 无 | — | 是否对称量化。对称量化只保存 scale；非对称量化额外保存 zero_point，可用性取决于 `dtype`/`scope` 组合。 | 无 |
| `method` | `string` | 必选 | 无 | — | 量化参数估计算法。算法按张量类型分属两套量化器：激活量化器支持 `minmax`、`histogram`、`none`（`none` 仅配合 `float`）；权重量化器支持 `minmax`、`mse_round`、`ssz`、`gptq` 等。具体可用值取决于 `dtype`、`scope`、`symmetric` 与对应量化器实现。 | 无 |
| `ext` | `object` | 可选 | `{}` | — | 量化器扩展参数，随 `method` 与量化器实现而定（如 gptq 的 `percdamp`/`group_size`）；空对象表示无扩展参数。 | 无 |

**配置约束**

- 激活 `scope` 支持 `per_tensor`（整张量一个尺度）、`per_token`（按 token）、`per_channel`（按通道）、`per_block`（按固定块）、`pd_mix`（Prefill/Decode 混合粒度）和 `dual_scale`（双尺度）；该组粒度仅适用于激活字段。
- 权重 `scope` 支持 `per_channel`（按通道）、`per_group`（按分组）、`per_block`（按固定块）、`dual_scale`（双尺度）和 `per_channel_neg_offset`（按通道且 offset 取反的部署语义）；不支持激活专用的 `per_tensor`、`per_token`、`pd_mix`。
- 除激活和权重外，其他张量角色可能定义额外粒度；以所属处理器配置页的约束为准。
- `dtype` 的可选范围取决于张量角色、量化方案和所属量化器实现；例如 `float` 表示不量化，此时激活使用 `method=none`，不能按其他整数/浮点量化类型理解。
- `method` 按张量角色分为两类：激活量化器支持 `minmax`、`histogram`、`none`，其中 `none` 仅配合 `dtype=float`；权重量化器支持 `minmax`、`mse_round`、`ssz`、`gptq` 等。
- `symmetric` 与 `ext` 也受 `dtype`、`scope`、`method` 和量化器实现约束；例如非对称量化 `symmetric=false` 需要实现支持 zero_point，`ext` 只能填写所选 `method` 声明的扩展参数。
- 上述粒度只是各角色允许的候选范围；最终 `(dtype, scope, symmetric, method)` 组合是否存在，仍以所属量化器/处理器的已注册实现为准，未注册的组合会在创建量化器时失败。

## 3. 完整配置参考

```yaml
apiversion: modelslim_v1
spec:
  process:
  - type: flatquant
    include:
    - '*'
    exclude: []
    strategies: []
    seed: 0
    diag_relu: true
    amp_dtype: bfloat16
    a_bits: 4
    a_groupsize: -1
    a_asym: false
    a_per_tensor: false
    w_bits: 4
    w_groupsize: -1
    w_asym: false
    epochs: 10
    cali_bsz: 4
    flat_lr: 0.001
    add_diag: true
    lwc: true
    lac: true
    diag_init: one_style
    diag_alpha: 0.3
    warmup: true
    deactive_amp: true
    tran_type: svd
```
