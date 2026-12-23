# Group Processor Usage Guide

## 1. Scope

This guide is intended for users who need to use the Group Processor (`type: group`) in the one-click quantization pipeline. The Group Processor is the DevKit component in msModelSlim for implementing **refined quantization strategies**: it encapsulates multiple processors (such as linear quantization and smooth processing) in one logical group, applies differentiated quantization configurations to different layers of a model, and **shares the inference process** during calibration. The benefit is that layered differentiated quantization is completed within a single calibration pass, which both improves strategy flexibility and avoids the calibration overhead caused by repeated inference of multiple independent processors.

Applicable scenarios:

- **Mixed quantization strategy**: for example, the Attention layers use W8A8 static quantization while the MLP layers use W8A8 dynamic quantization;
- **Sensitive layer protection**: use a higher bit width or a specific smooth algorithm for layers that are extremely sensitive to accuracy (such as `down_proj` or `gate`);
- **Multi-algorithm combination**: apply smooth processing (Smooth) and linear quantization (Linear Quant) in sequence to the same group of layers.

The Group Processor itself does not implement quantization formulas; the sub-processor fields are exactly the same as when the sub-processor is used independently. To check whether a model is on the officially validated list, see the [Foundation Model Support Matrix](../../model/README.md); for basic CLI usage, see the [One-Click Quantization Usage Guide](../../../user_guide/usage_one_click_quantization.md).

## 2. Inputs and Deliverables

| Type | Name | Source or Save Location | Format or Constraint | Acceptance Method |
| --- | --- | --- | --- | --- |
| Input | Target model and quantization objective | The model to be quantized and the deployment/evaluation plan | A clear mixed quantization or layered strategy: which layer families use which processor/bit width, and the accuracy and performance targets | Can explain why the Group Processor is used and where it sits in the overall quantization scheme |
| Input | Model adapter | User adaptation code, invoked through `--model_type` | Implements `PipelineInterface`; if a sub-algorithm in `configs` has a dedicated interface, that interface must also be implemented | Can be driven normally by the Runner and the processors |
| Input | Configuration constraints and practice baseline | The [group Configuration Guide](../../../api_reference/config/processor/group.md), an existing `lab_practice` recipe for the target model (if any), and the configuration guide of each sub-processor | Field names, supported `configs` combinations, and the application scope are consistent with the current version | The recommended starting point can be traced back to the current configuration definition or a validated practice |
| Input | Calibration data (when a sub-processor needs it) | The task `dataset`, the calibration set, or the model practice recipe | The data should represent the real input distribution; multiple data-dependent sub-processors mounted to the Group share the same calibration inference pass | Can be read normally by the current quantization pipeline and covers the main input forms |
| Deliverable | Group parameter configuration scheme | The `type: group` section in the user quantization YAML or task configuration | The `configs` values are valid and the layer family scope is explicit; the rationale for key sub-items is documented | Can serve as configuration input for the subsequent quantization pipeline and can reproduce the baseline selection in this guide |

## 3. Process Overview

The overall usage process of the Group Processor is as follows:

```mermaid
flowchart LR
  A[Confirm the mixed strategy<br/>and the sub-processors] --> B[Establish the recommended configuration]
  B --> C[Adjust the application scope<br/>and avoid duplicate quantization]
  C --> D[Write the complete task<br/>configuration and run it]
```

The key details of each stage are as follows:

- **Confirm the mixed strategy and the sub-processors**: list the layer families and target schemes (for example, W8A8 static for Attention and W8A8 dynamic for MLP), and confirm the processor `type` and the field requirements of each scheme when used independently; if a `lab_practice` recipe exists, reuse it first.
- **Establish the recommended configuration**: mount multiple processors that could each appear independently in `process` under the `configs` of the same `type: group` to establish a comparable baseline. Once mounted to the Group, data-dependent sub-processors share the same forward pass.
- **Adjust the application scope and avoid duplicate quantization**: use the `include` / `exclude` of each sub-item to delineate the layer families; when the same layer is matched by multiple sub-items it is processed in sequence, so `exclude` is normally used to avoid meaningless duplicate quantization.
- **Write the complete task configuration and run it**: after filling in task-level fields such as `dataset` and `save`, run the end-to-end process through the one-click quantization CLI, and when an exception occurs check scope overlaps first and whether the configuration was mistakenly written as multiple independent processors.

For the implementation, see [msmodelslim/core/devkit/group.py](../../../../../msmodelslim/core/devkit/group.py).

## 4. Procedure

### Step 1: Confirm the Mixed Strategy and the Sub-processors

**Goal**: clarify which algorithms/quantization schemes are applied to which layer families, and avoid stacking multiple independent processors without a purpose.

**Operation**:

1. List the layer families and strategies, for example: `*self_attn*` → W8A8 static; `*mlp*` → W8A8 dynamic with `*gate*` excluded.
2. Confirm the processor `type` corresponding to each strategy (such as `linear_quant` or `smooth_quant`) and its field requirements when used independently.
3. If the target model already has a `lab_practice` recipe, reuse its `type: group` and the application scope of each sub-processor first.

**Output**: a list mapping layer families to processor types and key parameters, which can be mapped directly to `configs` list items.

### Step 2: Establish the Recommended Configuration

**Operation**:

The following configuration establishes a comparable baseline for **W8A8 static + dynamic mixed quantization**.

```yaml
apiversion: modelslim_v1
# 1. Define the static quantization template (Anchor)
default_w8a8_static: &w8a8_static
  act:
    scope: "per_tensor"        # Static quantization
    dtype: "int8"
    symmetric: false
    method: "minmax"
  weight:
    scope: "per_channel"
    dtype: "int8"
    symmetric: true
    method: "minmax"

# 2. Define the dynamic quantization template (Anchor)
default_w8a8_dynamic: &w8a8_dynamic
  act:
    scope: "per_token"         # Dynamic quantization
    dtype: "int8"
    symmetric: true
    method: "minmax"
  weight:
    scope: "per_channel"
    dtype: "int8"
    symmetric: true
    method: "minmax"

spec:
  process:
    - type: "group"            # Use the Group Processor.
      configs:
        - type: "linear_quant" # Sub-processor 1: targeted at the Attention layer.
          qconfig: *w8a8_static
          include: ["*self_attn*"]

        - type: "linear_quant" # Sub-processor 2: targeted at the MLP layer.
          qconfig: *w8a8_dynamic
          include: ["*mlp*"]
          exclude: ["*gate*"]  # Exclude the gating layer for finer control.
```

The field definitions of `group` (`type` and `configs`) and their value ranges are governed by the configuration document; see the parameter list and the complete configuration reference in the [group Configuration Guide](../../../api_reference/config/processor/group.md). The fields of each sub-processor are exactly the same as when the sub-processor is used independently, so simply refer to the corresponding configuration document by `type`.

**Output**: a reproducible `type: group` configuration against which all subsequent scope and parameter adjustments are compared.

### Step 3: Adjust the Application Scope and Avoid Duplicate Quantization

**Operation**:

| Configuration Item | Meaning | Recommended Configuration | Selection and Adjustment Advice |
| --- | --- | --- | --- |
| `type` | Processor identifier, fixed to `group`. | Fixed. | Do not change. |
| `configs` | The list of sub-processors, executed in order. | Put the forward processors that need to share the calibration forward pass first. | The list order is the execution order; do not force unrelated steps that do not need shared inference into the same Group. |
| Sub-item `include` / `exclude` | Determines which modules enter the sub-processor. | Start from the layer family patterns (such as `*self_attn*` and `*mlp*`). | When the same layer is matched by multiple sub-items it is processed in sequence; repeatedly quantizing the same layer is normally not recommended, so use `exclude` to avoid it precisely. |

**Output**: a Group configuration whose application scopes have no overlapping conflicts (or where an overlap is a deliberate multi-stage process).

### Step 4: Write the Complete Task Configuration and Run It

**Goal**: embed the Group configuration into a complete `modelslim_v1` task (including `dataset`, `save`, and so on) and run one quantization through the CLI.

**Operation**:

1. Following the example in step 2, fill in `apiversion`, `spec.runner` (if needed), `dataset`, and `save`.
2. Run one-click quantization with the command line shown below, where `${MODEL_PATH}` is the floating-point weight directory, `${SAVE_PATH}` is the quantized weight output directory, `${MODEL_TYPE}` is the model adapter name (case-sensitive and consistent with the support matrix), and `${CONFIG}` is the path of the YAML containing `type: group`, for example `./group_mixed_w8a8.yaml`. `--device` takes `npu` or `cpu`; with multiple cards, write `--device_id 0` as `--device_id 0 1 2 3`

```bash
msmodelslim quant \
  --model_path "${MODEL_PATH}" \
  --save_path "${SAVE_PATH}" \
  --model_type "${MODEL_TYPE}" \
  --config "${CONFIG}" \
  --device npu \
  --device_id 0
```

**Output**: the complete quantized weights and description files are generated under `${SAVE_PATH}`.

**Exception Handling**:

- If the accuracy is abnormal and the log shows that the same module was quantized multiple times, check whether the `include`/`exclude` entries in `configs` overlap.
- If calibration slows down noticeably, confirm whether processors that should share the forward pass are still written as multiple independent top-level `process` items instead of being mounted under the same `group`.

## 5. Related Documents

| API or Document | Brief Description | Link |
| --- | --- | --- |
| group Configuration Guide | Field types, default values, and complete configuration constraints. | [group Configuration Guide](../../../api_reference/config/processor/group.md) |
| modelslim_v1 Configuration Guide | Task-level configuration such as runner, process, save, and dataset. | [modelslim_v1 Configuration Guide](../../../api_reference/config/quant/modelslim_v1.md) |
| DevKit Overview | DevKit index and domain boundaries. | [DevKit](../README.md) |
| Quantization Algorithm Overview | Usage guides for the algorithms that can be used as `configs` sub-items. | [Quantization Algorithms](../../quantization_algorithm/README.md) |
| One-Click Quantization Usage Guide | CLI parameters and the end-to-end process. | [One-Click Quantization Usage Guide](../../../user_guide/usage_one_click_quantization.md) |
