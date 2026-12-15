# Qwen3.8-Flash-Next量化说明

本文档介绍Qwen3.8-Flash-Next模型的量化方法，涵盖W4A8C8与W4A8C8 MXFP8两种量化策略及对应量化命令，适用于使用msModelSlim工具完成模型量化部署的用户。

## 模型介绍

[Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next)是Qwen团队发布的多模态模型，也是将支撑Qwen4的架构的实验性预览、该架构下首个开放权重的版本。

- **混合注意力与QSA**：Gated DeltaNet（GDN）与Qwen Sparse Attention（QSA）组合，QSA在micro-block级别处理，显著降低长上下文时延。
- **门控残差**：逐元素、数据相关的读门控与逐分支标量写门控，兼顾表达力、训练稳定性与推理开销。
- **n-gram嵌入**：以短n-gram索引的嵌入，提供计算更省、更适合卸载的参数扩展路径。
- **定制训练策略**：Muon与AdamW分类应用，取消Batch size warmup，直接以目标Batch size训练。

## 使用前准备

- 安装msModelSlim工具，详情请参见《[msModelSlim工具安装指南](../../docs/zh/install_guide/install_guide.md)》。

- transformers版本需要配置安装5.19.0版本：

  ```bash
  pip install transformers==5.19.0
  ```

## 支持的量化策略

| 模型 | 原始浮点权重 | 量化方式 | 推理框架支持 | 量化命令 |
|------|-------------|---------|-------------|---------|
| Qwen3.8-Flash-Next | [Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) | W4A8C8 | vLLM Ascend（Atlas A2/A3） | [W4A8C8](#qwen38-flash-next-w4a8c8) |
| Qwen3.8-Flash-Next | [Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) | W4A8C8 MXFP8 | vLLM Ascend（Ascend 950系列） | [W4A8C8 MXFP8](#qwen38-flash-next-w4a8c8-mxfp8) |

> [!NOTE]
>
> 点击量化命令列中的链接可跳转到对应的具体量化命令。

## 使用示例

请将${MODEL_PATH}替换为用户实际浮点权重路径，${SAVE_PATH}替换为量化权重保存路径。

### <span id="qwen38-flash-next-w4a8c8">Qwen3.8-Flash-Next W4A8C8量化</span>

该模型的量化已集成至《[一键量化](../../docs/zh/user_guide/usage_one_click_quantization.md)》。

```shell
msmodelslim quant \
    --model_path ${MODEL_PATH} \
    --save_path ${SAVE_PATH} \
    --device npu \
    --device_id 0 \
    --model_type Qwen3.8-Flash-Next \
    --quant_type w4a8c8 \
    --tags vLLM-Ascend Atlas_A3_Inference \
    --trust_remote_code true
```

### <span id="qwen38-flash-next-w4a8c8-mxfp8">Qwen3.8-Flash-Next W4A8C8 MXFP8量化</span>

该模型的量化已集成至《[一键量化](../../docs/zh/user_guide/usage_one_click_quantization.md)》。

```shell
msmodelslim quant \
    --model_path ${MODEL_PATH} \
    --save_path ${SAVE_PATH} \
    --device npu \
    --device_id 0 \
    --model_type Qwen3.8-Flash-Next \
    --quant_type w4a8c8 \
    --tags vLLM-Ascend Ascend_950 \
    --trust_remote_code true
```

## 量化特性

- **逐层量化**：以单层骨架启动，逐层懒加载、逐层量化、逐层保存，避免约360GB权重全量驻留。
- **PLE导出**：PLE（`ngram_embedding`，即n-gram嵌入表）在逐层阶段跳过、保存时流式导出；`spec.model_adapter.ple_quant_type`可选`bf16`（默认）、`int8_sym`、`mxfp8`。
- **MTP**：`mtp.layers.0`（Multi-Token Prediction，多Token预测层）作为独立层重建，Linear与QK使用data-free配方；如需静态V，可在配方中追加`fa3_quant`（`include: mtp.layers.*.self_attn`），由teacher-forced的V-only前向采集`fa_v`统计量。
- **平滑子图**：`flex_awq_ssz`作用于up-down子图（backbone路由专家与共享专家）。平滑子图指量化过程中以up-down结构组织的子图单元，由backbone路由专家与共享专家的up_proj → down_proj通路构成；`flex_awq_ssz`对每条通路做AWQ平滑（按通道缩放、抑制激活离群值）并搜索平滑系数，降低低比特权重的量化误差。

## 附录

- 《[modelslim_v1配置说明](../../docs/zh/api_reference/config/quant/modelslim_v1.md)》
- 《[一键量化使用指南](../../docs/zh/api_reference/cli/msmodelslim_quant.md)》
