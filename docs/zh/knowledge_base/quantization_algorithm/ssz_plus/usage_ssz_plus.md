# SSZ Plus 参数配置流程指南

## 1. 适用范围

本指南介绍如何在 `linear_quant` 处理器中启用 [SSZ Plus 权重量化算法](./term_ssz_plus.md)。当线性层采用 INT4 或 INT8 对称逐通道量化，且希望进一步降低权重重构误差时，可将 `qconfig.weight.method` 设为 `ssz_plus`。

使用已有 [SSZ](../ssz/term_ssz.md) 配方时，先确认目标层的权重是二维张量，且 `scope` 为 `per_channel`、`symmetric` 为 `true`。在此基础上，将 `method` 从 `ssz` 改为 `ssz_plus`，即可从迭代最小二乘切换到黄金分割搜索。

模型适配情况参见[大模型支持矩阵](../../model/README.md)。命令行基础用法参见[一键量化使用指南](../../../user_guide/usage_one_click_quantization.md)。

## 2. 输入和交付件

| 类型 | 名称 | 来源或保存位置 | 验收方式 |
| --- | --- | --- | --- |
| 输入 | 浮点模型权重 | 本地模型目录，包含模型配置和权重文件 | 模型适配器能加载目标模型并识别待量化的线性层 |
| 输入 | 量化基线 | 目标模型的 `lab_practice` 配方或已有量化 YAML | 位宽、量化粒度和层选择符合部署要求 |
| 按需输入 | 校准数据集 | 内置 `lab_calib/` 或自定义数据集 | 需要校准的处理器能读取样本，且样本覆盖主要输入场景 |
| 交付件 | SSZ Plus 量化配置 | 用户量化 YAML 中的 `spec.process` | 目标层选用 `ssz_plus`，配置可通过校验并用于复测 |

SSZ Plus 仅使用权重计算尺度。若同一流程包含 Flex AWQ SSZ 等依赖激活统计的处理器，仍需按该处理器的要求准备校准数据。

## 3. 算法流程

```mermaid
flowchart LR
    A[确定权重位宽] --> B[用 MinMax 初始化尺度]
    B --> C[评估初始尺度和两个黄金分割内点]
    C --> D[复用内点并逐轮缩小区间]
    D --> E[选取每通道误差最低的已评估尺度]
    E --> F[按选定尺度重新量化权重]
    F --> G[验证精度与耗时]
```

每个输出通道在初始尺度的 0.5 至 2 倍范围内独立搜索。每个候选均直接执行量化和反量化（QDQ），并计算权重重构均方误差（MSE）。初始化后，每轮复用一个内点和对应的误差，只评估一个新候选。

初始尺度也参与比较。只有当新候选的误差更小时，算法才替换该通道已记录的尺度。最终保存的量化权重由选定的尺度重新生成。

## 4. 推荐配置

以下 YAML 片段展示如何在已有量化任务中配置 INT4 对称逐通道权重量化。将 `weight` 部分合入目标 `linear_quant` 处理器，保留原配方的激活配置、层选择和保存设置。

```yaml
spec:
  process:
    - type: "linear_quant"
      qconfig:
        weight:
          scope: "per_channel"
          dtype: "int4"
          symmetric: true
          method: "ssz_plus"
          ext:
            step: 20
```

使用默认搜索轮数时，可省略整个 `ext`。若目标为 INT8 权重量化，将 `dtype` 改为 `int8` 并重新量化。W4A8 场景中的激活位宽和方法由 `qconfig.act` 单独指定。

## 5. 参数说明

以下字段均位于 `spec.process[].qconfig.weight` 下。

| 配置项 | 含义 | 取值与约束 |
| --- | --- | --- |
| `scope` | 权重量化粒度 | 固定为 `per_channel`，每个输出通道独立选择尺度 |
| `dtype` | 权重位宽 | 按部署要求选择 `int4` 或 `int8` |
| `symmetric` | 是否对称量化 | 固定为 `true`，偏移量为 0 |
| `method` | 权重量化方法 | 显式设置为 `ssz_plus` |
| `ext.step` | 黄金分割搜索的最大区间更新轮数 | 可选，默认 `20`，必须为正整数 |

`ext.step` 不包含初始化时的 3 次评估。设置为 `20` 时最多评估 23 次，设置为 `10` 时最多评估 13 次。如果所有通道都已收敛，搜索会提前结束。

每个通道的收敛条件为

```text
upper - lower <= max(1e-8, 1e-3 * max(abs(lower), abs(upper)))
```

其中 `lower` 和 `upper` 是当前搜索区间的上下界。相对容差和绝对容差固定为 `1e-3` 和 `1e-8`。旧配置中的 `ext.rtol` 和 `ext.atol` 会被忽略，可直接移除。

## 6. 调参与验收

1. **建立基线。** 固定模型权重、位宽、量化粒度、作用层、校准样本和评测环境。优先复用目标模型已有配方，记录 MinMax 或 SSZ 的重构误差、任务精度和离线量化耗时。
2. **比较搜索方法。** 将目标权重的 `method` 改为 `ssz_plus`，先用默认轮数复测。若原配方显式设置了 `ext.step`，需移除该字段才能使用 SSZ Plus 的默认值。
3. **调整搜索轮数。** 若 `flex_awq_ssz` 在平滑搜索中反复调用权重量化器，可在该处理器中试用 `step: 10`，最终的 `linear_quant` 仍使用默认值。两个处理器的 `qconfig.weight` 分别生效。降低轮数后需检查误差和耗时是否符合预期。
4. **验收整模结果。** 同时比较权重 MSE、目标任务得分和端到端量化耗时。量化误差曲线可能有多个局部极小值，权重 MSE 降低也不保证任务精度提高。若只有少数层出现明显回退，可通过 `exclude` 排除敏感层，或为这些层单独配置更高位宽。

## 7. 相关文档

| 文档 | 内容 |
| --- | --- |
| [SSZ Plus 术语说明](./term_ssz_plus.md) | 初始尺度、目标函数、黄金分割搜索和收敛条件 |
| [linear_quant 配置说明](../../../api_reference/config/processor/linear_quant.md) | 处理器字段类型、默认值和配置约束 |
| [modelslim_v1 配置说明](../../../api_reference/config/quant/modelslim_v1.md) | 任务级的运行、预处理、保存和数据集配置 |
| [权重量化使用指南](../../../user_guide/usage_weight_quantization.md) | 权重量化命令和操作步骤 |
