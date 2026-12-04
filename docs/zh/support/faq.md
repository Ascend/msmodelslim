<!--Metadata
title: "FAQ 总览（索引）"
description: "msModelSlim 常见问题统一索引，按安装/运行/硬件/精度/部署/告警六类导航至对应 FAQ 子文档；本页不含具体问答。"
keywords: "FAQ, 常见问题, 故障排查, 索引, Killed, pydantic, DeprecationWarning, 权重转换, MXFP8, VLM, 硬件兼容"
-->

# FAQ

> 本文档为 msModelSlim 常见问题（FAQ）的统一索引。FAQ 按主题拆分为多篇子文档，便于 AI 检索与快速定位；具体问答内容请在对应分类文档中查阅。

## 1. 分类索引

| 分类 | 覆盖问题 | 文档 |
|------|---------|------|
| 1. 安装与依赖 | pydantic 版本冲突、accelerate 依赖安装失败 | [faq_installation.md](./faq_installation.md) |
| 2. 运行与资源 | 进程 Killed、显存/内存不足（OOM）、CPU 线程超订导致卡住或段错误、OpenBLAS 线程告警 | [faq_runtime.md](./faq_runtime.md) |
| 3. 硬件兼容 | 硬件环境与算子兼容指引；新增 A3 SoC、310P/300I 算子与 BF16 限制、aclnn/kernel 自检 | [faq_hardware.md](./faq_hardware.md) |
| 4. 精度与调优 | 精度调优、异常定位指引；新增 VLM 敏感层排查 | [faq_precision.md](./faq_precision.md) |
| 5. 部署与推理 | MindIE / vLLM-Ascend 部署指引；新增 FP8/INT4→BF16、BF16→MXFP8 权重转换 | [faq_deployment.md](./faq_deployment.md) |
| 6. 告警与提示 | DeprecationWarning 等告警处理 | [faq_warning.md](./faq_warning.md) |

## 2. 检索指引

- **按主题定位**：从上方分类索引进入对应子文档。
- **按关键词搜索**：直接使用关键词（如 `Killed`、`pydantic`、`DT_BFLOAT16`）在各子文档或全文检索中定位。
- **AI 检索**：各子文档头部均含 AI 可读元数据（`title` / `description` / `keywords`），AI 可通过元数据快速判断文档相关性，减少全文读取带来的 token 开销。

## 3. 修订记录

| 日期 | 版本 | 变更说明 |
| --- | --- | --- |
| 2026-11-26 | v1.2 | 补充 CPU 敏感层分析/量化卡住与 OpenBLAS 线程告警说明。 |
| 2026-11-10 | v1.1 | 补充硬件兼容、VLM 敏感层排查、FP8/INT4→BF16 与 BF16→MXFP8 权重转换 FAQ；移除硬件/精度/部署分类的“预留”标记。 |
| 2026-08-17 | v1.0 | 首次发布：按《msModelSlim资料规范》重构 FAQ 体系，拆分为安装/运行/硬件/精度/部署/告警六类子文档并建立本文档统一索引；条目统一三段式，补齐缩写全称与关联文档链接；子文档头部采用 `title`/`description`/`keywords` 三字段可读元数据。 |
