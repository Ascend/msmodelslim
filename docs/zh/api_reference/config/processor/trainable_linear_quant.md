<!-- generated-by: tools.config_docgen ; class: msmodelslim.core.quantization_algorithm.trainable_linear_quant.config.processor_config.TrainableLinearQuantProcessorConfig -->
> **自动生成文档，请勿手工修改。**
>
> 本页由 `tools.config_docgen` 根据源码注解生成。
> 修改字段描述、类概述或校验逻辑后，请重新生成并提交生成稿。

# trainable_linear_quant 配置说明

## 1. 配置概述

可训练线性量化（TLQ）处理器配置。

| 项目 | 内容 |
|------|------|
| 配置类 | `TrainableLinearQuantProcessorConfig` |
| 源码 | [processor_config.py](../../../../../msmodelslim/core/quantization_algorithm/trainable_linear_quant/config/processor_config.py) |

## 2. 参数列表

<h3 id="2-1-trainable-linear-quant">2.1 TrainableLinearQuantProcessorConfig</h3>

| 字段路径 | 类型 | 必选/可选 | 默认值 | 取值范围或格式 | 含义 | 引用配置 |
|----------|------|-----------|--------|----------------|------|----------|
| `type` | `string` | 可选 | `trainable_linear_quant` | `trainable_linear_quant` | 处理器类型，固定为 `trainable_linear_quant`。 | 无 |
| `operations` | `list[object]` | 可选 | `[MinmaxTuneOpConfig(type='minmax_tune', lr=None), RoundTuneOpConfig(type='round_tune', lr=None)]` | 最少1项 | 可训练量化管线 OP 配置列表；每项含 type，其余字段由各插件定义 | 本页 <a href="#2-2-tlq-op-config">§2.2</a> |
| `strategies` | `list[object]` | 可选 | `[]` | 0项或≥1项 | 量化策略配置列表；未提供时为空列表，不应用量化策略；若显式提供则至少1项。 | 本页 <a href="#2-3-tlq-quant-strategy-config">§2.3</a> |
| `train_with_act_quant` | `bool` | 可选 | `false` | — | 块级训练前向是否对激活做伪量化（经 x_kernel）；false 与 autoround 的 train_with_act_quant=False 一致；导出 IR 仍由 qconfig.act 决定，不受此项影响 | 无 |
| `enable_quanted_input` | `bool` | 可选 | `false` | — | 是否将本层量化前向结果作为下一层训练/量化传播的旁路输入（q_input）；不影响浮点 teacher：Runner 层间 datas 始终传递 teacher 输出 | 无 |
| `train_config` | `object` | 可选 | 见嵌套配置默认值 | — | 块级 Trainer 超参：iters、gradient_accumulate_steps、select_best、lr（或 learning_rate）、loss_type；各 OP 可单独配置 lr 覆盖全局值 | 本页 <a href="#2-4-block-train-config">§2.4</a> |

**配置约束**

- 归一化 operations：接受单个 dict 或列表；未提供或格式不合法时回退为默认 minmax_tune + round_tune 管线。

<h3 id="2-2-tlq-op-config">2.2 TLQOpConfig</h3>

可训练 TLQ 算子（Op）插件配置。

| 字段路径 | 类型 | 必选/可选 | 默认值 | 取值范围或格式 | 含义 | 引用配置 |
|----------|------|-----------|--------|----------------|------|----------|
| `type` | `string` | 必选 | 无 | — | 算子类型，分派具体 TLQ 算子（如 `minmax_tune`、`round_tune`）。 | 无 |
| `lr` | `float / null` | 可选 | `null` | >0.0；或 null | 该 Op 可训练参数学习率；未指定时使用 train_config.lr | 无 |

**配置约束**

- 无。

**派生类**

| 配置类 | `type` | 说明 | 文档 |
|--------|----------|------|------|
| `MinmaxTuneOpConfig` | `minmax_tune` | Minmax 调优操作配置：通过可学习缩放参数调整权重的对称量化范围。 | 本页 <a href="#2-2-1-minmax-tune">§2.2.1</a> |
| `RoundTuneOpConfig` | `round_tune` | 舍入调优操作配置：通过可学习舍入偏移优化权重量化误差。 | 本页 <a href="#2-2-2-round-tune">§2.2.2</a> |
| `TrainableSmoothOpConfig` | `trainable_smooth` | 可训练平滑操作配置：联合训练权重缩放与激活平滑迁移系数。 | 本页 <a href="#2-2-3-trainable-smooth">§2.2.3</a> |

<h4 id="2-2-1-minmax-tune">2.2.1 MinmaxTuneOpConfig</h4>

Minmax 调优操作配置：通过可学习缩放参数调整权重的对称量化范围。

| 字段路径 | 类型 | 必选/可选 | 默认值 | 取值范围或格式 | 含义 | 引用配置 |
|----------|------|-----------|--------|----------------|------|----------|
| `type` | `string` | 可选 | `minmax_tune` | `minmax_tune` | 插件类型：minmax_tune | 无 |
| `lr` | `float / null` | 可选 | `null` | >0.0；或 null | 该操作的学习率；未设置时使用处理器级默认学习率。 | 无 |

**配置约束**

- 无。

<h4 id="2-2-2-round-tune">2.2.2 RoundTuneOpConfig</h4>

舍入调优操作配置：通过可学习舍入偏移优化权重量化误差。

| 字段路径 | 类型 | 必选/可选 | 默认值 | 取值范围或格式 | 含义 | 引用配置 |
|----------|------|-----------|--------|----------------|------|----------|
| `type` | `string` | 可选 | `round_tune` | `round_tune` | 插件类型：round_tune | 无 |
| `lr` | `float / null` | 可选 | `null` | >0.0；或 null | 该操作的学习率；未设置时使用处理器级默认学习率。 | 无 |

**配置约束**

- 无。

<h4 id="2-2-3-trainable-smooth">2.2.3 TrainableSmoothOpConfig</h4>

可训练平滑操作配置：联合训练权重缩放与激活平滑迁移系数。

| 字段路径 | 类型 | 必选/可选 | 默认值 | 取值范围或格式 | 含义 | 引用配置 |
|----------|------|-----------|--------|----------------|------|----------|
| `type` | `string` | 可选 | `trainable_smooth` | `trainable_smooth` | 插件类型：trainable_smooth | 无 |
| `lr` | `float / null` | 可选 | `null` | >0.0；或 null | 该操作的学习率；未设置时使用处理器级默认学习率。 | 无 |
| `enable_subgraph_type` | `list[string]` | 可选 | `['norm-linear', 'linear-linear', 'ov', 'up-down', 'non-fusion']` | — | 启用的 Smooth 子图类型，须为 SMOOTH_SUPPORTED_SUBGRAPH_TYPES 子集 | 无 |
| `include` | `list[string] / null` | 可选 | `null` | — | 子图入口 include 通配 | 无 |
| `exclude` | `list[string] / null` | 可选 | `null` | — | 子图入口 exclude 通配 | 无 |

**配置约束**

- 校验 `enable_subgraph_type` 必须为 `SMOOTH_SUPPORTED_SUBGRAPH_TYPES` 的子集。

<h3 id="2-3-tlq-quant-strategy-config">2.3 QuantStrategyConfig</h3>

trainable_linear_quant 量化策略：对匹配的线性层应用一组可训练量化配置。

| 字段路径 | 类型 | 必选/可选 | 默认值 | 取值范围或格式 | 含义 | 引用配置 |
|----------|------|-----------|--------|----------------|------|----------|
| `qconfig` | `object` | 必选 | 无 | — | 激活与权重的量化配置，见<a href="#2-3-1-linear-qconfig">《LinearQConfig 配置说明》</a>。 | 本页 <a href="#2-3-1-linear-qconfig">§2.3.1</a> |
| `include` | `list[string]` | 可选 | `['*']` | — | 包含的模块名称模式，默认 `*` 匹配全部模块 | 无 |
| `exclude` | `list[string]` | 可选 | `[]` | — | 排除的模块名称模式，优先级高于 `include` | 无 |

**配置约束**

- 校验 qconfig：dtype/method 组合须有对应 TLQ kernel 支持，否则报错。

<h4 id="2-3-1-linear-qconfig">2.3.1 LinearQConfig</h4>

线性层（Linear）的量化配置，含激活与权重两路量化。

| 字段路径 | 类型 | 必选/可选 | 默认值 | 取值范围或格式 | 含义 | 引用配置 |
|----------|------|-----------|--------|----------------|------|----------|
| `act` | `object` | 可选 | `{'dtype': 'float', 'scope': 'per_tensor', 'symmetric': True, 'method': 'none'}` | — | 激活值的量化配置。由激活量化器实现，`method` 支持 `minmax`、`histogram`、`none`；`scope` 支持 `per_tensor`、`per_token`、`per_channel` 等；激活 `per_channel` 仅支持 `int8`、`fp8_e4m3`、`mxfp8` 配合 `method=minmax`。默认 `float`（不量化激活），仅对权重做量化。 | 本页 <a href="#2-3-2-qconfig">§2.3.2</a> |
| `weight` | `object` | 必选 | 无 | — | 权重的量化配置，必选。由权重量化器实现，`method` 支持 `minmax`、`mse_round`、`ssz`、`gptq` 等；`scope` 支持 `per_channel`、`per_group`、`per_block` 等，不支持 `per_tensor`/`per_token`。 | 本页 <a href="#2-3-2-qconfig">§2.3.2</a> |

**配置约束**

- 无。

<h4 id="2-3-2-qconfig">2.3.2 QConfig</h4>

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

<h3 id="2-4-block-train-config">2.4 BlockTrainConfig</h3>

块级训练（block train）超参配置。

| 字段路径 | 类型 | 必选/可选 | 默认值 | 取值范围或格式 | 含义 | 引用配置 |
|----------|------|-----------|--------|----------------|------|----------|
| `iters` | `int` | 可选 | `50` | ≥0 | 块级训练迭代次数；为 0 时 Trainer 跳过优化 | 无 |
| `gradient_accumulate_steps` | `int` | 可选 | `8` | ≥1 | 梯度累加步数，用于在有限显存下调节等效 batch | 无 |
| `lr` | `float` | 可选 | `0.01` | >0.0 | 全局基础学习率（别名 `learning_rate`） | 无 |
| `select_best` | `object` | 可选 | 见嵌套配置默认值 | — | 最优 iter 快照策略（按 mode 区分字段：ema / min_loss / last） | 本页 <a href="#2-4-1-selectbestconfig">§2.4.1</a> |
| `loss_type` | `string` | 可选 | `l1` | `l1`、`custom_outlier` | 块级训练损失：l1（L1Loss reduction=none）、custom_outlier（0.3*全量 L1 + 0.7*3σ 内区域 L1） | 无 |
| `train_seed` | `int` | 可选 | `42` | — | 块级训练随机种子（用于 sample 打乱与确定性算子） | 无 |

**配置约束**

- 无。

<h4 id="2-4-1-selectbestconfig">2.4.1 SelectBestConfig（按 <code>mode</code> 分派）</h4>

**派生类**

| 配置类 | `mode` | 说明 | 文档 |
|--------|----------|------|------|
| `EmaSelectBest` | `ema` | EMA 滑动平均选最优；支持 early stop。 | 本页 <a href="#2-4-2-ema-select-best">§2.4.2</a> |
| `MinLossSelectBest` | `min_loss` | 当轮 loss 历史最小值选最优；支持 early stop。 | 本页 <a href="#2-4-3-min-loss-select-best">§2.4.3</a> |
| `LastSelectBest` | `last` | 仅保存 iter 0 与最后一轮；无 early stop。 | 本页 <a href="#2-4-4-last-select-best">§2.4.4</a> |

<h4 id="2-4-2-ema-select-best">2.4.2 EmaSelectBest</h4>

EMA 滑动平均选最优；支持 early stop。

| 字段路径 | 类型 | 必选/可选 | 默认值 | 取值范围或格式 | 含义 | 引用配置 |
|----------|------|-----------|--------|----------------|------|----------|
| `mode` | `string` | 可选 | `ema` | `ema` | 选取策略：ema | 无 |
| `ema_beta` | `float` | 可选 | `0.7` | >0.0；≤1.0 | best_loss 的 EMA 衰减系数 | 无 |
| `ema_window_size` | `int` | 可选 | `5` | ≥1 | mean_loss 滑动平均窗口长度 | 无 |
| `early_stop_patience` | `int` | 可选 | `-1` | ≥-1 | 连续多少 iter 无更优快照后早停；-1 表示禁用 | 无 |

**配置约束**

- 无。

<h4 id="2-4-3-min-loss-select-best">2.4.3 MinLossSelectBest</h4>

当轮 loss 历史最小值选最优；支持 early stop。

| 字段路径 | 类型 | 必选/可选 | 默认值 | 取值范围或格式 | 含义 | 引用配置 |
|----------|------|-----------|--------|----------------|------|----------|
| `mode` | `string` | 可选 | `min_loss` | `min_loss` | 选取策略：min_loss | 无 |
| `early_stop_patience` | `int` | 可选 | `-1` | ≥-1 | 连续多少 iter 无更优快照后早停；-1 表示禁用 | 无 |

**配置约束**

- 无。

<h4 id="2-4-4-last-select-best">2.4.4 LastSelectBest</h4>

仅保存 iter 0 与最后一轮；无 early stop。

| 字段路径 | 类型 | 必选/可选 | 默认值 | 取值范围或格式 | 含义 | 引用配置 |
|----------|------|-----------|--------|----------------|------|----------|
| `mode` | `string` | 可选 | `last` | `last` | 选取策略：last | 无 |

**配置约束**

- 无。

## 3. 完整配置参考

```yaml
apiversion: modelslim_v1
spec:
  process:
  - type: trainable_linear_quant
    operations:
    - type: minmax_tune
      lr: null
    - type: round_tune
      lr: null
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
    train_with_act_quant: false
    enable_quanted_input: false
    train_config:
      iters: 50
      gradient_accumulate_steps: 8
      lr: 0.01
      select_best:
        mode: ema
        ema_beta: 0.7
        ema_window_size: 5
        early_stop_patience: -1
      loss_type: l1
      train_seed: 42
```
