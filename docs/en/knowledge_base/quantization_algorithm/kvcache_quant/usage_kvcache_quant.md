# KVCache Quant Parameter Configuration Workflow Guide

## 1. Scope

This guide is intended for users who need to use the [KVCache Quant Cache Quantization Algorithm](./term_kvcache_quant.md). As a cache quantization processor (`dynamic_cache`), KVCache Quant performs INT8 quantization on the Key/Value states written to the KV cache, reducing cache memory usage and improving long-sequence inference efficiency.

Applicable scenarios:

- KV cache memory usage becomes a bottleneck in long-sequence inference, so the K/V states need to be reduced from floating point to INT8.
- You need to collect K/V ranges by channel and preserve per-channel quantization granularity to match the cache quantization operator on the deployment side.

For whether a model is on the official preverified list, see the [Foundation Model Support Matrix](../../model/README.md). For a quick introduction to basic CLI usage, see the [One-Click Quantization Usage Guide](../../../user_guide/usage_one_click_quantization.md).

## 2. Inputs and Deliverables

| Type | Name | Source or Storage Location | Format or Constraints | Acceptance Criteria |
| --- | --- | --- | --- | --- |
| Input | Target model and quantization objective | Model to be quantized and the deployment/evaluation plan | Specify the target numeric format or bit width, the target modules, the accuracy/performance objectives, and the deployment constraints | Explain why this algorithm is chosen and its role in the overall quantization plan |
| Input | Model adapter | User adaptation code invoked via `--model_type` | Implements the `PipelineInterface` interface | Can be driven normally by the runner and the processor |
| Input | Configuration constraints and practice baseline | Configuration description of this algorithm and the existing `lab_practice` recipe of the target model (if any) | Field names, supported combinations, scope, and model adaptation are consistent with the current version | The recommended starting point can be traced to the current configuration definition or to verified practice |
| Input | Calibration data (when required by the algorithm) | Task `dataset`, calibration set, or model practice recipe | The data must represent the real input distribution. For multi-stage algorithms, keep the data distribution consistent across stages | Can be read normally by the current quantization workflow and covers the main input forms |
| Deliverable | KVCache Quant parameter configuration plan | User quantization YAML or task configuration | Parameter values are valid and the scope is explicit. The rationale for key parameters is documented | Can serve as algorithm configuration input for subsequent quantization workflows and can reproduce the baseline selection in this guide |

## 3. Process Overview

The overall workflow of KVCache Quant is as follows:

```mermaid
flowchart LR
    A[Adapt model<br/>Pipeline interface] --> B[Set C8/KV Cache<br/>target]
    B --> C[Collect Key/Value<br/>ranges by channel]
    C --> D[Generate<br/>INT8 scales]
    D --> E[Quantize data<br/>written to cache]
    E --> F[Verify long-sequence<br/>accuracy/memory]
```

Key details of each stage are as follows:

- **Adapt the model pipeline interface**: The adapter must implement `PipelineInterface` (the basic pipeline interface). The quantization runner and the processor drive the model only through standard pipeline methods. Model adaptation must be completed before KVCache Quant can be run.
- **Set the C8/KV Cache target**: Lock in the `dtype + scope + symmetric + method` combination. The current `dynamic_cache` processor accepts only `per_channel` granularity.
- **Collect Key/Value ranges by channel**: Run forward passes with calibration data (50 samples are recommended), rearrange the KV tensors, and then collect ranges by channel.
- **Generate INT8 scales**: Generate quantization parameters based on the symmetric/asymmetric selection. INT8 is the mainstream KV Cache bit width in repository practice.
- **Quantize data written to cache**: Write quantized K/V layer by layer within the scope defined by `include/exclude`. The scope determines which modules are included in cache quantization.
- **Verify long-sequence accuracy and memory**: Compare accuracy and memory gains under long-sequence inputs. If necessary, use KV Smooth or layer-scope fallback to mitigate accuracy loss.

## 4. Procedure

### Step 1: Adapt the model pipeline interface

**Goal**: The quantization tool cannot directly operate on models of arbitrary structures. An adapter is required to convert model operations into standard methods. The calibration and pseudo-quantization of the KV cache by the `dynamic_cache` processor are driven through standard pipeline methods. The model adapter only needs to implement the basic pipeline interface. Model adaptation must be completed before KVCache Quant can be run.

**Procedure**: The model adaptation code must implement the following interfaces, which are aggregated and provided by `msmodelslim.model.interface_hub`:

1. **`PipelineInterface`** (`ModelSlimPipelineInterfaceV1`): The basic pipeline interface, responsible for model loading (`init_model`), data preprocessing (`handle_dataset`), layer-by-layer traversal (`generate_model_visit`), and layer-by-layer forward passes (`generate_model_forward`). The quantization runner and the processor drive the model only through these standard methods, regardless of the internal model structure.

For standard open-source LLMs implemented with HuggingFace Transformers, you are advised to build the adapter through combined inheritance:

```python
from msmodelslim.model.interface_hub import (
    IModel,
    ModelInfoInterface,
    ModelSlimPipelineInterfaceV1 as PipelineInterface,
)

class MyModelAdapter(TransformersModel, ModelInfoInterface, PipelineInterface):
    pass
```

In the subsequent quantization command, reference this adapter with `--model_type MyModelAdapter`.

To develop new model adaptation code, see the [LLM Model Integration Quantization Workflow Guide](../../ptq/llm/integration_guide_large_language_model_quantization.md). Note that model adaptation must be completed before the subsequent quantization workflow can run.

**Output**: A usable model adapter registered in the framework and invoked through `--model_type`.

### Step 2: Establish the recommended configuration

**Procedure**:

The following configuration establishes a **first comparable baseline**. If the target model already has a `lab_practice` recipe, use the verified recipe first, and then refer to this section to understand why each parameter is chosen.

```yaml
spec:
  process:
    - type: "dynamic_cache"
      qconfig:
        scope: "per_channel"
        dtype: "int8"
        symmetric: true
        method: "minmax"
      include: ["*"]
      exclude: []
```

**Output**: A reproducible recommended configuration that serves as the comparison baseline for all subsequent parameter adjustments.

### Step 3: Select and adjust parameters

**Procedure**:

| Parameter | Meaning (Principle) | Recommended Configuration | Selection and Adjustment Advice |
| --- | --- | --- | --- |
| `type` | Processor identifier, fixed to `dynamic_cache`. It calibrates and pseudo-quantizes the K/V states of the Transformers DynamicCache for deployment. | Fixed. | Do not adjust. |
| `qconfig.scope` | The current DynamicCacheQuantProcessor accepts only `per_channel` in its source code. During processing it rearranges the KV tensors and then collects ranges by channel. | Fixed to `per_channel`. | Other scope values directly violate the constraints of the current processor. When a different granularity is required, use another KV/FA solution. |
| `qconfig.dtype` | Numeric format of the KV cache. Both current `dynamic_cache` practices in the repository use INT8. | Prefer `int8`. | Try a lower bit width or another format only when both the corresponding quantizer and the deployment chain support it. KV Cache error keeps entering the attention computation as the sequence grows, so do not choose the bit width based on memory gain alone. |
| `qconfig.symmetric` | Whether to quantize the K/V channels symmetrically. Repository practice uses `true`. | Prefer `true`. | Compare with `false` only when the activation distribution is confirmed to be clearly shifted and both the corresponding per-channel asymmetric activation quantizer and the deployment side support it. Recalibrate after switching. |
| `qconfig.method` | Quantization parameter estimation method. The repository `dynamic_cache` practices use MinMax. | `minmax` is recommended. | Establish the C8 baseline with the simple and stable MinMax method first. Do not directly apply methods such as GPTQ/SSZ that are dedicated to linear weights. Validity is determined by the registered combinations of AutoActQuantizer. |
| `include` | Scope allowlist. Module name patterns determine which matched modules enter the current algorithm. It only determines where the algorithm is applied and does not change the internal formula. | Start with `["*"]` when there is no model-specific recipe. When a `lab_practice` recipe exists, follow its module scope directly. | First ensure that the scope covers the intended modules, and then check accuracy. If the scope is too broad, a few incompatible or sensitive layers can amplify the overall risk. If the scope is too narrow, the benefit of the algorithm may not be visible. When narrowing the scope, adjust by structure family or known sensitive layers. It is not advisable to remove large ranges of layers based only on layer IDs. |
| `exclude` | Scope denylist. Matched modules are excluded from the `include` candidates and take precedence over `include`. This is suitable for protecting sensitive layers, the first and last layers, or model-specific incompatible structures. | Keep the list empty by default. Add entries only when a practice recipe, a compatibility constraint, or a sensitivity result provides clear evidence. | Prefer small-scope fallback through `exclude` for local accuracy issues, as this preserves the benefit more easily than raising the bit width of the whole model or disabling the entire algorithm. After each added exclusion, confirm that the wildcard has not accidentally affected neighboring modules. |

#### Parameter Combinations and Selection Order

The degrees of freedom of the current DynamicCache implementation are limited. **Per-channel is a hard constraint and the repository baseline is INT8 + symmetric + MinMax**. Address accuracy issues with KV Smooth, layer-scope fallback, or better-calibrated data rather than switching to unverified granularities. Change only one variable per round, and keep the same calibration set and evaluation set. If an adjustment brings no stable benefit, return to the previous baseline.

**Output**: An algorithm parameter plan that completes single-variable tuning, with a clear selection rationale and tuning direction for every key field.

### Step 4: Write the quantization configuration and run the command

**Goal**: Integrate the above steps into a complete YAML quantization configuration file and start the quantization workflow through the CLI.

#### Complete Example: KVCache Quant C8 + W8A8 Dynamic Quantization (Recommended Starting Point)

##### Configuration file: `kvcache_c8_w8a8.yaml`

```yaml
apiversion: modelslim_v1
spec:
  runner: auto
  process:
    - type: dynamic_cache           # KV Cache INT8 per-channel quantization
      qconfig:
        scope: per_channel
        dtype: int8
        symmetric: true
        method: minmax
      include: ["*"]
    - type: linear_quant            # Connect to W8A8 dynamic quantization
      qconfig:
        act:
          dtype: int8
          scope: per_token
          symmetric: true
          method: minmax
        weight:
          dtype: int8
          scope: per_channel
          symmetric: true
          method: minmax
      include: ["*"]
  save:
    - type: ascendv1_saver          # Standard save format for Ascend inference
  dataset: mix_calib.jsonl          # Built-in mixed calibration set
```

##### Run the command (single-card quantization)

```bash
msmodelslim quant \
  --model_path <float model directory> \
  --save_path <quantized weight output directory> \
  --model_type <model adapter name> \
  --config ./kvcache_c8_w8a8.yaml \
  --device npu \
  --device_id 0
```

**Output**: Complete quantized weight files and description files are generated in the directory specified by `--save_path`.

## 5. Terminology

| Term | Brief Description | Link |
| --- | --- | --- |
| KVCache Quant Cache Quantization Algorithm | Describes the definition, core principle, key properties, applicable scenarios, and limitations of this algorithm. | [KVCache Quant Cache Quantization Algorithm Terminology Entry](./term_kvcache_quant.md) |

## 6. Related Documents

| API or Document | Brief Description | Link |
| --- | --- | --- |
| `PipelineInterface` | Model pipeline interface, aggregated and exported by `msmodelslim.model.interface_hub`. | [Interface hub module](../../../../../msmodelslim/model/interface_hub.py) |
| dynamic_cache configuration description | Field types, default values, valid values, and full configuration constraints. | [dynamic_cache Configuration Description](../../../api_reference/config/processor/dynamic_cache.md) |
| modelslim_v1 configuration description | Consult this when you need to explore advanced task-level configurations such as runner, prior, save, and dataset. | [modelslim_v1 Configuration Description](../../../api_reference/config/quant/modelslim_v1.md) |
| Weight Quantization Usage Guide | User guide: quantization command parameters and complete usage instructions. | [Weight Quantization Usage Guide](../../../user_guide/usage_weight_quantization.md) |
