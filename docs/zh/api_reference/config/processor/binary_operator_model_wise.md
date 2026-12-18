<!-- generated-by: tools.config_docgen ; class: msmodelslim.core.quantization_algorithm.analysis.binary_operator_model_wise.processor.BinaryOperatorModelWiseProcessorConfig -->
> **自动生成文档，请勿手工修改。**
>
> 本页由 `tools.config_docgen` 根据源码注解生成。
> 修改字段描述、类概述或校验逻辑后，请重新生成并提交生成稿。

# binary_operator_model_wise 配置说明

## 1. 配置概述

模型级敏感度分析配置（对比模型最终输出，使用 MSE 指标）

| 项目 | 内容 |
|------|------|
| 配置类 | `BinaryOperatorModelWiseProcessorConfig` |
| 源码 | [processor.py](../../../../../msmodelslim/core/quantization_algorithm/analysis/binary_operator_model_wise/processor.py) |

## 2. 参数列表

<h3 id="2-1-binary-operator-model-wise">2.1 BinaryOperatorModelWiseProcessorConfig</h3>

| 字段路径 | 类型 | 必选/可选 | 默认值 | 取值范围或格式 | 含义 | 引用配置 |
|----------|------|-----------|--------|----------------|------|----------|
| `type` | `string` | 可选 | `binary_operator_model_wise` | `binary_operator_model_wise` | 处理器类型，固定为 `binary_operator_model_wise`。 | 无 |
| `metrics` | `string` | 可选 | `mse_model_wise` | — | 分析指标：`mse_model_wise`（对比模型最终输出） | 无 |
| `quant_modules` | `list[string]` | 可选 | `['*']` | 列表元素：字符串长度 ≤ 200 | 与 linear_quant.include、CLI --quant_modules 一致；用于结果展示名后缀，如 model.layers.2 (*mlp*)。实际量化范围以 linear_quant 为准。 | 无 |
| `configs` | `list[object]` | 可选 | `[]` | — | 量化子处理器配置列表，用于进行量化-反量化 | 本页 <a href="#2-2-autoprocessorconfig">§2.2</a> |

**配置约束**

- 无。

<h3 id="2-2-autoprocessorconfig">2.2 《<a href="linear_quant.md">AutoProcessorConfig</a>》</h3>

**派生类**

| 配置类 | `type` | 说明 | 文档 |
|--------|----------|------|------|
| `AdaptRotationProcessorConfig` | `adapt_rotation` | 自适应旋转（adapt_rotation）处理器配置。 | 《[adapt_rotation 配置说明](adapt_rotation.md)》 |
| `AutoroundProcessorConfig` | `autoround_quant` | autoround 量化处理器配置。 | 《[autoround_quant 配置说明](autoround_quant.md)》 |
| `AWQProcessorConfig` | `awq` | AWQ（Activation-aware Weight Quantization）处理器配置。 | 《[awq 配置说明](awq.md)》 |
| `BinaryAnalysisProcessorConfig` | `binary_analysis` | 二值（有/无量化）敏感度分析处理器配置。 | 《[binary_analysis 配置说明](binary_analysis.md)》 |
| `BinaryOperatorLayerWiseProcessorConfig` | `binary_operator_layer_wise` | 逐层敏感度分析处理器配置（对比逐块浮点与量化输出）。 | 《[binary_operator_layer_wise 配置说明](binary_operator_layer_wise.md)》 |
| `BinaryOperatorModelWiseProcessorConfig` | `binary_operator_model_wise` | 模型级敏感度分析配置（对比模型最终输出，使用 MSE 指标） | 本页 <a href="#2-1-binary-operator-model-wise">§2.1</a> |
| `DynamicCacheProcessorConfig` | `dynamic_cache` | KV cache 量化处理器配置。 | 《[dynamic_cache 配置说明](dynamic_cache.md)》 |
| `FA3QuantProcessorConfig` | `fa3_quant` | FA3（FlashAttention-3）量化处理器配置。 | 《[fa3_quant 配置说明](fa3_quant.md)》 |
| `FlatQuantProcessorConfig` | `flatquant` | FlatQuant处理器配置：定义量化训练参数、策略、混合精度等 | 《[flatquant 配置说明](flatquant.md)》 |
| `FlexAWQSSZProcessorConfig` | `flex_awq_ssz` | Flex AWQ SSZ 离群值抑制处理器配置。 | 《[flex_awq_ssz 配置说明](flex_awq_ssz.md)》 |
| `FlexSmoothQuantProcessorConfig` | `flex_smooth_quant` | FlexSmoothQuant 平滑量化处理器配置。 | 《[flex_smooth_quant 配置说明](flex_smooth_quant.md)》 |
| `FloatSparseProcessorConfig` | `float_sparse` | 浮点稀疏处理器配置。 | 《[float_sparse 配置说明](float_sparse.md)》 |
| `GroupProcessorConfig` | `group` | 处理器合并器配置。 | 《[group 配置说明](group.md)》 |
| `IterSmoothProcessorConfig` | `iter_smooth` | 迭代平滑（IterativeSmooth）处理器配置。 | 《[iter_smooth 配置说明](iter_smooth.md)》 |
| `KVSmoothProcessorConfig` | `kv_smooth` | KV cache 平滑处理器配置。 | 《[kv_smooth 配置说明](kv_smooth.md)》 |
| `LinearProcessorConfig` | `linear_quant` | 线性层（Linear）量化处理器配置。 | 《[linear_quant 配置说明](linear_quant.md)》 |
| `LoadProcessorConfig` | `load` | 模块加载/卸载处理器配置。 | 《[load 配置说明](load.md)》 |
| `OASQProcessorConfig` | `oasq` | OASQ（Outlier-Aware Smooth Quantization）处理器配置。 | 《[oasq 配置说明](oasq.md)》 |
| `OnlineQuaRotProcessorConfig` | `online_quarot` | 在线 QuaRot 旋转处理器配置。 | 《[online_quarot 配置说明](online_quarot.md)》 |
| `OscarProcessorConfig` | `oscar` | OSCAR 离线旋转处理器配置；目标层与折叠策略由模型 adapter 声明。 | 《[oscar 配置说明](oscar.md)》 |
| `PRQuantProcessorConfig` | `prquant` | 对目标投影执行通道置换和残差量化。PRQuant 流程的通道平滑可复用任意支持目标 `up-down` 子图的前置平滑处理器。 | 《[prquant 配置说明](prquant.md)》 |
| `QuaRotProcessorConfig` | `quarot` | QuaRot（离线旋转）处理器配置。 | 《[quarot 配置说明](quarot.md)》 |
| `QuantSaveProcessorConfig` | `saver` | 统一保存处理器配置。 | 《[saver 配置说明](saver.md)》 |
| `SmoothQuantProcessorConfig` | `smooth_quant` | SmoothQuant 平滑量化处理器配置。 | 《[smooth_quant 配置说明](smooth_quant.md)》 |
| `SVDResidualProcessorConfig` | `svd_res` | SVD 残差（低秩补偿）处理器配置。 | 《[svd_res 配置说明](svd_res.md)》 |
| `TrainableLinearQuantProcessorConfig` | `trainable_linear_quant` | 可训练线性量化（TLQ）处理器配置。 | 《[trainable_linear_quant 配置说明](trainable_linear_quant.md)》 |
| `UnaryAnalysisProcessorConfig` | `unary_analysis` | 一元（无量化）敏感度分析处理器配置。 | 《[unary_analysis 配置说明](unary_analysis.md)》 |

## 3. 完整配置参考

```yaml
apiversion: modelslim_v1
spec:
  process:
  - type: binary_operator_model_wise
    metrics: mse_model_wise
    quant_modules:
    - '*'
    configs: []
```
