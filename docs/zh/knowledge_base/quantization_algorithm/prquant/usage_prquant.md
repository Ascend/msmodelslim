# PRQuant 置换残差量化算法使用指南

## 1. 适用范围

本指南说明当前 PRQuant 接入实现的配置与验证流程。处理目标为具有 gate_proj、up_proj、down_proj 的门控 MLP。

## 2. 输入与交付件

| 类型 | 内容 | 要求 |
| --- | --- | --- |
| 输入 | 浮点模型目录 | 可由所选模型适配器加载 |
| 输入 | 校准数据 | 按数据加载器要求准备；确认示例 mix_calib.jsonl 的来源与解析位置 |
| 输入 | YAML 配置 | `modelslim_v1` 协议，依次配置 `flex_smooth_quant` 和 `prquant`，使用 `ascendv1_saver` 保存 |
| 交付件 | 量化权重、描述文件和模型配置 | 按 `export_mode` 检查张量布局及中间宽度 |
| 验证 | 推理端实现 | 支持对应的量化布局和模型尺寸 |

## 3. 操作步骤

### 步骤 1：准备环境与模型

按仓库源码安装说明准备环境，确认所选模型适配器实现了 `PRQuantInterface`，并可完成原始模型加载与校准前向。记录模型 revision、硬件、CANN、PyTorch、Transformers、ModelSlim 和推理框架版本。

### 步骤 2：准备配置与校准数据

参考仓库示例 `lab_practice/qwen3_moe/qwen3-30b-a3b-prquant-w4a4.yaml`。

示例对专家 down_proj 使用 PRQuant MXFP4 权重与激活，同时变换并量化同组 gate_proj/up_proj。

`export_mode` 默认为 `dual_branch`，分别保存主权重 Q1 和非空残差权重 Q2。`expanded` 将残差并入增广的标准 MXFP4 权重。在 Qwen3-30B 示例中选用 `expanded` 时，`top_n=128` 会将专家中间宽度从 768 扩展到 896，导出配置中的 `moe_intermediate_size` 随之更新。

示例的 `verified_tags` 标记 `Qwen3-30B` 的 `Ascend_950` 硬件场景。核对 `config_id` 与配置文件名一致，并确认数据加载器可以找到 `mix_calib.jsonl`。

#### 配置专家投影的通道平滑

通道平滑是 PRQuant 算法的一步。示例复用仓库现有的 `flex_smooth_quant` 处理器，也可换用任意支持目标 `up-down` 子图的平滑处理器。平滑完成后，由 `prquant` 处理器执行通道置换和残差量化。以下片段展示示例在 `spec.process` 中的执行顺序。

```yaml
spec:
  process:
    - type: flex_smooth_quant
      enable_subgraph_type:
        - up-down
      include:
        - "model.layers.*.mlp.experts.*.up_proj"
    - type: prquant
      top_n: 128
      include:
        - "model.layers.*.mlp.experts.*.down_proj"
```

`flex_smooth_quant` 按 `up-down` 子图的源投影 `up_proj` 匹配，`prquant` 按目标投影 `down_proj` 匹配。上述示例省略了 `alpha` 和 `beta`，FlexSmooth 会根据 INT8 重建误差联合搜索两个参数。手动调参时，在 `flex_smooth_quant` 中同时设置 `alpha` 和 `beta`，二者均须大于 0 且小于 1。参数说明见 [FlexSmoothQuant 配置参考](../../../api_reference/config/processor/flex_smooth_quant.md)。

### 步骤 3：执行量化

以下是基于 CLI 文档的命令模板，尚未完成实际模型验证。将所有占位项替换成实际值后执行：

```bash
msmodelslim quant \
  --model_type <实际模型适配器名称> \
  --model_path <浮点模型目录> \
  --save_path <输出目录> \
  --config lab_practice/qwen3_moe/qwen3-30b-a3b-prquant-w4a4.yaml \
  --device npu
```

记录实际执行命令与日志，确认目标专家层被匹配并完成转换。

若 FlexSmooth 未采集到目标 `down_proj` 的校准激活，日志会记录模块路径并提示跳过该目标的平滑。PRQuant 继续量化权重，`top_n > 0` 时仍按权重选取补偿通道并量化残差。

### 步骤 4：检查导出并运行推理

- `dual_branch` 检查主权重、非空残差权重及各自的 scale。从模型结构获取 Q1 的逻辑输入宽度，从导出的 `residual_width` 标量获取 Q2 宽度并选取重排后输入的尾部通道。宽度为 0 时跳过 Q2。使用支持 `W4A4_MXFP4_PRQUANT` 的推理端验证主分支与残差分支相加的结果。
- `expanded` 检查三个投影的 `W4A4_MXFP4` 权重和 scale，以及导出 `config.json` 中的中间宽度。验证 `gate/up` 直接生成匹配 `down` 输入宽度的激活。

## 4. 调参建议

- 从默认的 `top_n=32` 开始，结合模型和部署预算评估残差覆盖范围。
- 在 `dual_branch` 模式下对比 `top_n=0` 与非零配置，观察残差分支的收益和开销。

## 5. 常见问题

| 问题 | 检查方向 |
| --- | --- |
| 目标层没有转换 | 核对实际模块名称、include/exclude 和三投影结构 |
| 配置校验失败 | 核对 `top_n` 是否为非负整数、`include` 和 `exclude` 是否为字符串列表，并检查是否填写了参数表之外的字段 |
| Q2 张量缺失 | 核对 `export_mode` 和 `top_n`，`dual_branch` 会独立导出非空残差 |
| 扩展导出校验失败 | 核对 `top_n` 和原始中间宽度是否均为 32 的正整数倍，并检查投影组覆盖范围 |
| 导出后不能加载 | 核对推理实现支持的布局、量化类型和中间宽度 |
| 精度下降 | 检查校准覆盖、残差通道数及推理端计算一致性 |

## 6. 关联文档

- [算法原理](term_prquant.md)
- [参数参考](../../../api_reference/config/processor/prquant.md)
- [AscendV1 格式说明](../../quantization_format/ascendv1/ascendv1_usage.md)
