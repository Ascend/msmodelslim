# DevKit

DevKit is the **orchestration and resource management** capability in the msModelSlim V1 quantization pipeline. It is attached to `spec.process[]` (or injected by the framework) and dispatched by `type`, but it is not part of the quantization algorithm itself. The algorithm is responsible for **how to quantize**, while DevKit is responsible for **how to combine and execute**.

> **Reading suggestion**: Usage guides are provided for the DevKit components that have been opened to external users. For field-level types, default values, and the complete YAML reference, see the corresponding `type` page in *[Configuration Reference Navigation](../../api_reference/config/README.md)*. The source code is located in [`msmodelslim/core/devkit/`](../../../../msmodelslim/core/devkit/).

## 1. Component Classification

DevKit components are classified according to their responsibilities in the quantization pipeline:

| Classification | Responsibility | Component |
|------|------|------|
| **Quantization calibration** | Orchestrates calibration forward passes and merges processors that require shared calibration inference, reducing repeated computation | `group` |
| **Devices and resources** | Manages module on/off device and memory before and after processing (injected by the framework side, generally not written manually) | `load` |
| **Persist results to disk** | Writes quantization results in the configured format (usually driven by `spec.save[]` / the framework side) | `save` |

Currently, only `group` in the **quantization calibration** classification provides an external usage guide; `load` / `save` are retained in the source code for pipeline use.

## 2. Component Index

| Classification | Component | `type` | Purpose | Usage Guide |
|------|------|--------|------|----------|
| Quantization calibration | Group | `group` | Merges multiple forward processors and shares calibration inference | [Group Processor Usage Guide](group/usage_group.md) |

## 3. Boundaries with Adjacent Domains

| Domain | Relationship |
|------|------|
| [Quantization algorithm](../quantization_algorithm/README.md) | Algorithm processors can appear in `group.configs` or be listed alongside DevKit components in `process`; DevKit does not implement quantization formulas |
| [Quantization format](../quantization_format/README.md) | The persist-to-disk format is configured by `spec.save[]` (such as `ascendv1_saver`); see the quantization format domain for details |
| [Quantization schema](../quantization_schema/README.md) | The schema describes the IR / FakeQuant structure; DevKit does not define new schemas |

## 4. Source Code Location

```text
msmodelslim/core/devkit/
├── __init__.py
├── group.py          # type: group (quantization calibration)
├── load.py           # type: load (devices and resources)
└── save.py           # type: saver (persist results to disk)
```
