<!-- generated-by: tools.config_docgen ; class: msmodelslim.core.quantization_algorithm.prquant.processor.PRQuantProcessorConfig -->
> **自动生成文档，请勿手工修改。**
>
> 本页由 `tools.config_docgen` 根据源码注解生成。
> 修改字段描述、类概述或校验逻辑后，请重新生成并提交生成稿。

# prquant 配置说明

## 1. 配置概述

对目标投影执行通道置换和残差量化。PRQuant 流程的通道平滑可复用任意支持目标 `up-down` 子图的前置平滑处理器。

| 项目 | 内容 |
|------|------|
| 配置类 | `PRQuantProcessorConfig` |
| 源码 | [processor.py](../../../../../msmodelslim/core/quantization_algorithm/prquant/processor.py) |

## 2. 参数列表

<h3 id="2-1-prquant">2.1 PRQuantProcessorConfig</h3>

| 字段路径 | 类型 | 必选/可选 | 默认值 | 取值范围或格式 | 含义 | 引用配置 |
|----------|------|-----------|--------|----------------|------|----------|
| `type` | `string` | 可选 | `prquant` | `prquant` | 处理器类型，固定为 prquant。 | 无 |
| `include` | `list[string]` | 可选 | `['*']` | 列表元素：字符串长度 ≤ 200 | 包含的 down_proj 名称模式，默认匹配所有目标，空列表表示不匹配。 | 无 |
| `exclude` | `list[string]` | 可选 | `[]` | 列表元素：字符串长度 ≤ 200 | 排除的 down_proj 名称模式，优先级高于 include。 | 无 |
| `top_n` | `int` | 可选 | `32` | ≥0 | 补偿通道数上限。dual_branch 中 0 表示跳过补偿，expanded 要求为 MXFP4 块大小的正整数倍。 | 无 |
| `export_mode` | `string` | 可选 | `dual_branch` | `dual_branch`、`expanded` | dual_branch 分开导出主权重 Q1 和非空残差权重 Q2。expanded 仅适用于融合子图，将两支权重拼接成标准 MXFP4 权重，并扩展相邻 gate/up 投影。 | 无 |

**配置约束**

- 无。

## 3. 完整配置参考

```yaml
apiversion: modelslim_v1
spec:
  process:
  - type: prquant
    include:
    - '*'
    exclude: []
    top_n: 32
    export_mode: dual_branch
```
