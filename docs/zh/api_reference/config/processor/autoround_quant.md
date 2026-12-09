<!-- generated-by: tools.config_docgen ; class: msmodelslim.core.quantization_algorithm.quant.autoround.AutoroundProcessorConfig -->
> **自动生成文档，请勿手工修改。**
>
> 本页由 `tools.config_docgen` 根据源码注解生成。
> 修改字段描述、类概述或校验逻辑后，请重新生成并提交生成稿。

# autoround_quant 配置说明

## 1. 配置概述

autoround 量化处理器配置。

| 项目 | 内容 |
|------|------|
| 配置类 | `AutoroundProcessorConfig` |
| 源码 | [autoround.py](../../../../../msmodelslim/core/quantization_algorithm/quant/autoround.py) |

## 2. 参数列表

<h3 id="2-1-autoround-quant">2.1 AutoroundProcessorConfig</h3>

| 字段路径 | 类型 | 必选/可选 | 默认值 | 取值范围或格式 | 含义 | 引用配置 |
|----------|------|-----------|--------|----------------|------|----------|
| `type` | `string` | 可选 | `autoround_quant` | `autoround_quant` | 处理器类型，固定为 `autoround_quant`。 | 无 |
| `iters` | `int` | 可选 | `10` | >0 | 迭代次数，必须大于0 | 无 |
| `enable_minmax_tuning` | `bool` | 可选 | `true` | — | 是否启用最小最大值调优 | 无 |
| `enable_round_tuning` | `bool` | 可选 | `true` | — | 是否启用舍入调优 | 无 |
| `strategies` | `list[object]` | 可选 | `[]` | — | 量化策略配置列表，至少配置一个 | 本页 <a href="#2-2-autoround-quant-strategy-config">§2.2</a> |

**配置约束**

- 校验 strategies：非空；每个 strategy 的 qconfig 满足 group_size 规则（scope=per_group 时 ext.group_size 必须为正整数，scope≠per_group 时不得含 group_size）；并通过量化器 layer 配置预检。

<h3 id="2-2-autoround-quant-strategy-config">2.2 QuantStrategyConfig</h3>

autoround 量化策略：对匹配的线性层应用一组量化配置。

| 字段路径 | 类型 | 必选/可选 | 默认值 | 取值范围或格式 | 含义 | 引用配置 |
|----------|------|-----------|--------|----------------|------|----------|
| `qconfig` | `object` | 必选 | 无 | — | 激活与权重的量化配置，见<a href="#2-2-1-linear-qconfig">《LinearQConfig 配置说明》</a>。 | 本页 <a href="#2-2-1-linear-qconfig">§2.2.1</a> |
| `include` | `list[string]` | 可选 | `['*']` | 列表元素：字符串长度 ≤ 200 | 包含的模块名称模式，默认 `*` 匹配全部模块 | 无 |
| `exclude` | `list[string]` | 可选 | `[]` | 列表元素：字符串长度 ≤ 200 | 排除的模块名称模式，优先级高于 `include` | 无 |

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
  - type: autoround_quant
    iters: 10
    enable_minmax_tuning: true
    enable_round_tuning: true
    strategies:
    - qconfig:
        act:
          dtype: float
          scope: per_tensor
          symmetric: true
          method: none
        weight:
          dtype: int8
          scope: per_channel
          symmetric: true
          method: minmax
          ext: {}
      include:
      - '*'
      exclude: []
```
