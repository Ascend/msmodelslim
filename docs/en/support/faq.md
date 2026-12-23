<!--Metadata
title: "FAQ Overview (Index)"
description: "A unified index of msModelSlim frequently asked questions (FAQ), navigating to the corresponding FAQ sub-document by six categories (installation, runtime, hardware, accuracy, deployment, and warnings); this page contains no specific questions or answers."
keywords: "FAQ, frequently asked questions, troubleshooting, index, Killed, pydantic, DeprecationWarning, weight conversion, MXFP8, VLM, hardware compatibility"
-->

# FAQ

> This document is the unified index of msModelSlim frequently asked questions (FAQ). The FAQ is split into multiple sub-documents by topic so that it can be retrieved by AI and located quickly; for the specific questions and answers, see the corresponding category document.

## 1. Category Index

| Category | Covered Questions | Document |
|------|---------|------|
| 1. Installation and Dependencies | pydantic version conflicts, accelerate dependency installation failures | [faq_installation.md](./faq_installation.md) |
| 2. Runtime and Resources | process Killed, insufficient device memory/memory (OOM), stuck or segmentation fault caused by CPU thread oversubscription, OpenBLAS thread warnings | [faq_runtime.md](./faq_runtime.md) |
| 3. Hardware Compatibility | guidance on hardware environments and operator compatibility; new A3 SoC, 310P/300I operator and BF16 restrictions, aclnn/Kernel self-checks | [faq_hardware.md](./faq_hardware.md) |
| 4. Accuracy and Tuning | guidance on accuracy tuning and anomaly localization; new VLM sensitive layer troubleshooting | [faq_precision.md](./faq_precision.md) |
| 5. Deployment and Inference | MindIE / vLLM-Ascend deployment guidance; new FP8/INT4→BF16 and BF16→MXFP8 weight conversion | [faq_deployment.md](./faq_deployment.md) |
| 6. Warnings and Prompts | handling of DeprecationWarning and other warnings | [faq_warning.md](./faq_warning.md) |

## 2. Retrieval Guide

- **Locate by topic**: start from the category index above and open the corresponding sub-document.
- **Search by keyword**: use a keyword directly (for example, `Killed`, `pydantic`, or `DT_BFLOAT16`) to locate the entry in a sub-document or in a full-text search.
- **AI retrieval**: every sub-document starts with AI-readable metadata (`title` / `description` / `keywords`), which lets an AI quickly judge whether a document is relevant and reduces the token cost of reading it in full.

## 3. Revision History

| Date | Version | Change Description |
| --- | --- | --- |
| 2026-11-26 | v1.2 | Added notes on CPU sensitive layer analysis/quantization getting stuck and on OpenBLAS thread warnings. |
| 2026-11-10 | v1.1 | Added FAQ entries for hardware compatibility, VLM sensitive layer troubleshooting, FP8/INT4→BF16, and BF16→MXFP8 weight conversion; removed the "reserved" markers from the hardware, accuracy, and deployment categories. |
| 2026-08-17 | v1.0 | First release: rebuilt the FAQ system per the msModelSlim documentation specification, split it into six sub-documents (installation/runtime/hardware/accuracy/deployment/warnings) and established this document as the unified index; entries follow a unified three-part structure, abbreviations are expanded and related document links added; sub-document headers adopt the `title`/`description`/`keywords` three-field readable metadata. |
