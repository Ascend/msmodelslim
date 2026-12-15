<!-- generated-by: tools.config_docgen ; class: msmodelslim.core.quantization_algorithm.oscar.processor.OscarProcessorConfig -->
> **自动生成文档，请勿手工修改。**
>
> 本页由 `tools.config_docgen` 根据源码注解生成。
> 修改字段描述、类概述或校验逻辑后，请重新生成并提交生成稿。

# oscar 配置说明

## 1. 配置概述

OSCAR 离线旋转处理器配置；目标层与折叠策略由模型 adapter 声明。

| 项目 | 内容 |
|------|------|
| 配置类 | `OscarProcessorConfig` |
| 源码 | [processor.py](../../../../../msmodelslim/core/quantization_algorithm/oscar/processor.py) |

## 2. 参数列表

<h3 id="2-1-oscar">2.1 OscarProcessorConfig</h3>

| 字段路径 | 类型 | 必选/可选 | 默认值 | 取值范围或格式 | 含义 | 引用配置 |
|----------|------|-----------|--------|----------------|------|----------|
| `type` | `string` | 可选 | `oscar` | `oscar` | 处理器类型，固定为 `oscar`。 | 无 |
| `include` | `list[string]` | 可选 | `[]` | — | 参与 OSCAR 的模块名模式；为空表示全部 | 无 |
| `exclude` | `list[string]` | 可选 | `[]` | — | 排除的模块名模式，优先级高于 include | 无 |

**配置约束**

- 无。

## 3. 完整配置参考

```yaml
apiversion: modelslim_v1
spec:
  process:
  - type: oscar
    include: []
    exclude: []
```
