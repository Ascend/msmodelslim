# OSCAR 注意力旋转量化算法使用指南

## 1. 适用范围

本指南面向需要在模型中启用 [OSCAR](./term_oscar.md) 的用户。OSCAR 是一种数据驱动的 Attention 旋转预处理算法，通常作为低比特量化的前置步骤，用于平滑 Q/K/V 激活分布。

适用场景：

- Attention Q/K/V 激活存在明显通道离群，低比特量化精度不足；
- 模型 adapter 已支持 OSCAR 挂点创建和 forward 注入；
- 希望使用校准数据拟合每层旋转，而不是固定 Hadamard 旋转。

模型是否在官方支持列表中，请参考《[大模型支持矩阵](../../model/README.md)》。当前 Qwen3.5-35B-A3B adapter 已接入 OSCAR；其他模型需要先实现 `OscarInterface`。

## 2. 输入和交付件

| 类型 | 名称 | 来源或保存位置 | 格式或约束 | 验收方式 |
| --- | --- | --- | --- | --- |
| 输入 | 浮点模型权重目录 | 模型下载或本地路径 | HuggingFace 格式，含 `config.json` 及 `*.safetensors` 分片 | 可被目标 Transformers 版本正常加载 |
| 输入 | 模型适配器 | 用户适配代码，通过 `--model_type` 调用 | 实现 `OscarInterface` 及相关 model adapter 接口 | 能创建 OSCAR 挂点并完成 forward 注入 |
| 输入 | 校准数据集 | 工具内置 `lab_calib/` 或用户自定义路径 | JSONL/JSON 格式文本 Prompt | 可被 adapter `handle_dataset` 编码为前向张量 |
| 输入 | 量化配置文件 | 本地 YAML 文件 | 符合 `modelslim_v1` 协议规范 | 通过模式校验 |
| 交付件 | 量化权重目录 | `--save_path` 指定路径 | 含 `quant_model_description.json` 及 `*.safetensors` 分片 | 导出完整，旋转张量可被加载 |

## 3. 流程总览

整体流程与第 4 节的 4 个操作步骤一一对应：

```mermaid
flowchart LR
    A[步骤 1：适配 OscarInterface] --> B[步骤 2：配置 oscar processor]
    B --> C[步骤 3：执行校准<br/>采集 Q/K/V → 拟合 → 安装]
    C --> D[步骤 4：导出与验证]
```

## 4. 操作步骤

### 步骤 1：模型适配

模型 adapter 需要实现 `OscarInterface`：

```python
from msmodelslim.model.interface_hub import OscarInterface

class MyModelAdapter(OscarInterface):
    def get_oscar_info(self, model, prefix=""):
        # 1. 在每层 full attention 上创建 q_rot/k_rot/v_rot/o_rot 挂点
        ...
        # 2. 用接口上的计划类型声明配置，无需从算法目录导入
        return {
            "model.layers.0.self_attn": OscarInterface.OscarInfo(
                rotations=(
                    OscarInterface.OscarRotation(
                        required_modules=(q_rot,),
                        custom_compute=None,
                        composition="r_h_pbr",
                        applications=(
                            OscarInterface.OscarApplication("q", target_module=q_rot),
                            OscarInterface.OscarApplication("k", target_module=k_rot),
                        ),
                    ),
                    OscarInterface.OscarRotation(
                        required_modules=(q_rot, k_rot, v_rot),
                        custom_compute=OscarInterface.compute_value_rotation,
                        composition="r_h_pbr",
                        applications=(
                            OscarInterface.OscarApplication("v", target_module=v_rot),
                            OscarInterface.OscarApplication("o", target_module=o_rot, transpose=True),
                        ),
                    ),
                ),
            )
        }

    def inject_oscar_placeholders(self, root_name, root_module, should_inject):
        ...
```

`get_oscar_info` 的关键点：

- 创建 `q_rot`、`k_rot`、`v_rot`、`o_rot` 挂点；
- 挂点同时作为 observation point 和 rotation install point；
- 每个挂点保存完整路径，用于导出；
- `required_modules` 是观测点，`applications` 是最终安装/折叠点。

具体实现可参考 `msmodelslim/model/qwen3_5_moe/model_adapter.py`。

### 步骤 2：配置 YAML

OSCAR 通过 processor 接入：

```yaml
apiversion: modelslim_v1
spec:
  process:
    - type: "oscar"
      include:
        - "*self_attn*"
      exclude:
        - "mtp*"
```

字段说明：

| 字段 | 类型 | 默认 | 说明 |
| --- | --- | --- | --- |
| `type` | string | `oscar` | 处理器类型 |
| `include` | list[string] | `[]` | 参与 OSCAR 的模块名模式；为空表示全部 |
| `exclude` | list[string] | `[]` | 排除的模块名模式，优先级高于 include |

`max_tokens` 等标定预算在 adapter 返回的 `OscarInfo` 中配置，不在 YAML 中配置；默认 45000，适配器可覆盖。

### 步骤 3：执行校准

```bash
msmodelslim quant \
  --model_path /path/to/model \
  --save_path /path/to/export \
  --model_type MyModelAdapter \
  --config /path/to/oscar.yaml \
  --calibration_dataset /path/to/calib.jsonl
```

执行过程：

1. 适配器在 `get_oscar_info` 中创建挂点并返回每层计划，processor 调用它取得计划；
2. 校准前向采集 Q/K/V；
3. 根据统计拟合 `R_QK` 和 `R_V`；
4. 安装在线旋转模块，或把旋转折叠进 Linear；
5. 继续执行后续量化 processor。

### 步骤 4：导出与验证

导出后应确认：

- `quant_model_description.json` 中包含 `q_rot`、`k_rot`、`v_rot`、`o_rot` 张量；
- Q/K 共享同一旋转，满足 `q_rot == k_rot`；
- V/O 满足 `v_rot.T == o_rot`；
- 每个旋转矩阵满足 `R R^T ≈ I`；
- 加载导出件后，推理输出与浮点模型保持可接受误差。

## 5. 参数建议

| 场景 | 建议 |
| --- | --- |
| 首次尝试 | 使用 `composition="r_h_pbr"` |
| head_dim 不是 2 的幂 | 改用 `composition="plain"` 或避免 Hadamard |
| 只折叠 V/O | 在 V/O 的 `OscarApplication` 上填 `fold_target`（目标 Linear）；挂点仍需保留为 identity，forward 会调用它 |
| 只在线 Q/K | Q/K 的 application 不填 `fold_target`，V/O 的 application 填 `fold_target`；两者可在同一层共存 |
| 校准数据 | 与推理场景同分布，避免过短或单一模板 |

## 6. 常见问题

### Q1：为什么 Q/K 共用 `R_QK`？

Attention 的 Q/K 内积决定分数。若 Q 和 K 使用同一个正交矩阵，内积在旋转后保持不变；分别使用不同旋转会破坏这个等价关系。

### Q2：为什么 V 需要 Attention 加权协方差？

V 对输出的影响由 Attention 分数加权，因此直接对 V 做普通协方差不能反映其在 Attention 输出中的实际贡献。OSCAR 使用加权协方差拟合 $R_V$。

### Q3：旋转应该放在 KV Cache 前还是后？

当前实现放在 KV Cache 写入之前。这样 Cache 中保存的是旋转后的 K/V，避免 Cache 量化后再观测造成统计口径不一致。

### Q4：导出件如何验证？

请检查旋转张量的正交性、Q/K 一致性、V/O 转置一致性；如导出件不满足这些关系，加载后可能出现 Attention 输出异常。

## 7. 相关文档

- 《[OSCAR 词条](./term_oscar.md)》
- 《[OSCAR 配置说明](../../../api_reference/config/processor/oscar.md)》
- 《[QuaRot 使用指南](../quarot/usage_quarot.md)》
- 《[FA3 Quant 使用指南](../fa3_quant/usage_fa3_quant.md)》
