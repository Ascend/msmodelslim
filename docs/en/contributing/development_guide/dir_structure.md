# Project Directory Structure Overview

The msModelSlim project has tracked the evolution of AI from small models to foundation models. To embrace the wave of foundation model quantization, msModelSlim has developed a hierarchically decoupled framework for foundation model quantization, called the V1 framework, and classifies the earlier small-model compression capabilities (pruning, distillation, quantization) under the V0 framework. You are advised to use the V1 framework, and your contributions to its development are welcome. The msModelSlim V1 framework is still evolving and does not yet fully cover the capabilities of the V0 framework or the small-model compression features, so legacy code is still needed to fill the gaps. Currently, V0 and V1 code coexist in the same repository; they are isolated by directory as much as possible and will be gradually unified later. V0 source code is distributed in the top-level `ascend_utils/`, `modelslim/`, `precision_tool/`, and `security/` directories of the repository, as well as the `common/`, `mindspore/`, `onnx/`, `pytorch/`, and `quant/` directories under `msmodelslim/`.

## Top-Level Directory Structure of the Repository

```text
msmodelslim/
├── ascend_utils/          # Base dependencies for small-model pruning, quantization, distillation, and other compression features (V0 framework)
├── config/                # Global configuration directory (V1 framework)
├── docs/                  # Project documentation, such as installation guides, quick start, algorithm descriptions, feature guides, and case studies
├── example/               # Quantization examples for each model (mainly V0 framework quantization scripts, but V1 quantization process FAQs are managed here uniformly)
├── lab_calib/             # Quantization calibration dataset examples, such as json, jsonl, and images (V1 framework)
├── lab_practice/          # Best-practice quantization configurations for each model (V1 framework)
├── modelslim/             # Compatible modelslim alias (V0 framework)
├── msmodelslim/           # V1 framework source code
├── pre-commit/            # Git pre-commit check configuration
├── precision_tool/        # Pseudo-quantization accuracy evaluation tool (V0 framework)
├── security/              # Security check basic module (V0 framework)
├── skills/                # Agent Skills (documentation management, quant installation/adaptation/quantization/strategy/tuning/evaluation, etc.)
├── test/                  # Test cases and test scripts
├── tools/                 # Development and documentation generation tools
├── build.py               # Build script: dependency fetching, compilation, installation, and testing
├── install.sh             # Installation script
├── mkdocs.yml             # Documentation site configuration
├── requirements.txt       # Third-party dependency list
├── pytest.ini             # Test configuration
├── README.md              # Project overview and usage instructions
├── README_EN.md           # English project overview and usage instructions
├── LICENSE                # Open source license
├── OWNERS                 # Code maintenance approval configuration
└── setup.py               # Packaging and installation configuration script
```

## `msmodelslim/` Directory Structure

```text
msmodelslim/
├── app/              # Application layer, providing "one-click quantization, auto tuning, and model sensitive layer analysis"
├── cli/              # Interface layer, command-line interface and feature subcommands
├── common/           # Compression logic unrelated to AI frameworks, such as knowledge distillation, low-rank decomposition, and pruning (V0 framework)
├── core/             # Domain layer, business knowledge base for quantization algorithms, schemas, formats, DevKit, etc. (V1 framework)
├── infra/            # Infrastructure layer, adaptation for various external dependencies (V1 framework)
├── mindspore/        # Adaptation and function implementation for the MindSpore framework (V0 framework)
├── model/            # Model adaptation, such as DeepSeek and Qwen (V1 framework)
├── onnx/             # Adaptation and function implementation for the ONNX framework (V0 framework)
├── pytorch/          # Adaptation and function implementation for the PyTorch framework (V0 framework)
├── quant/            # Multimodal quantization (V0 framework)
├── utils/            # Common modules, such as logging, configuration, validation, and security (V1 framework)
├── Third_Party_Open_Source_Software_Notice    # Third-party open source software notice
└── __init__.py
```

> NOTE: The following sections focus on the V1 framework directories (`app/`, `cli/`, `core/`, `infra/`, `model/`, and `utils/`).

### `app/` Directory Structure

```text
app/                          # Application layer, providing "one-click quantization, auto tuning, and model sensitive layer analysis"
├── __init__.py
├── analysis/                    # Model sensitive layer analysis
│   ├── __init__.py
│   ├── application.py               # Business flow of model sensitive layer analysis
│   └── result_displayer_infra.py    # Infrastructure requirement for "result display" raised by model sensitive layer analysis
├── auto_tuning/                 # Auto tuning
│   ├── __init__.py
│   ├── application.py               # Business flow of auto tuning
│   ├── evaluation_service_infra.py  # Infrastructure requirement for "evaluation" raised by auto tuning
│   ├── model_info_interface.py      # Model adaptation requirement for "model information retrieval" raised by auto tuning
│   ├── plan_manager_infra.py        # Infrastructure requirement for "tuning plan management" raised by auto tuning
│   ├── practice_accuracy_infra.py   # Infrastructure requirement for "quantization configuration accuracy cache" raised by auto tuning
│   ├── practice_history_infra.py    # Infrastructure requirement for "tuning history management" raised by auto tuning
│   └── practice_manager_infra.py    # Infrastructure requirement for "best practice management" raised by auto tuning
├── eval/                        # Fake quantization evaluation
│   ├── __init__.py
│   ├── application.py               # Business flow of fake quantization evaluation
│   └── result_displayer_infra.py    # Infrastructure requirement for "result display" raised by fake quantization evaluation
├── naive_quantization/          # One-click quantization
│   ├── __init__.py
│   ├── application.py               # Business flow of one-click quantization
│   ├── model_info_interface.py      # Model adaptation requirement for "model information retrieval" raised by one-click quantization
│   └── practice_manager_infra.py    # Infrastructure requirement for "best practice management" raised by one-click quantization
└── train/                       # Training
    ├── __init__.py
    ├── proxy/                       # Training task proxy
    └── qat/                         # Quantization-aware training
```

### `cli/` Directory Structure

```text
cli/                          # Interface layer, command-line interface and feature subcommands
├── __init__.py
├── __main__.py                   # Main entry point of the msmodelslim command
├── logo.py                       # Command-line logo and version information
├── utils.py                      # Common command-line utilities
├── analysis/                     # Model sensitive layer analysis subcommand
│   ├── __init__.py
│   └── __main__.py                   # Entry point of the msmodelslim analyze command
├── auto_tuning/                  # Auto tuning subcommand
│   ├── __init__.py
│   └── __main__.py                   # Entry point of the msmodelslim tune command
├── eval/                         # Fake quantization evaluation subcommand
│   ├── __init__.py
│   └── __main__.py                   # Entry point of the msmodelslim eval command
└── naive_quantization/           # One-click quantization subcommand
    ├── __init__.py
    └── __main__.py                   # Entry point of the msmodelslim quant command
```

### `core/` Directory Structure

```text
core/                     # Domain layer, accumulates and manages quantization knowledge by domain
├── __init__.py
├── analysis_service/         # Model sensitive layer analysis service
├── base/                     # Base protocols for processors and scheduling requests
├── const.py                  # Common enumerations such as device types and quantization types
├── context/                  # Context that passes and aggregates intermediate results between flows
├── convert/                  # Types, configurations, and protocols for offline weight conversion
├── devkit/                    # Grouping, loading, and saving in the quantization flow
│   ├── __init__.py
│   ├── group.py                  # Merges multiple processors to reduce calibration runs
│   ├── load.py                   # Loads or unloads modules before and after the pipeline
│   └── save.py                   # Saves quantization results in the specified format
├── dtype_ops/                # Quantization and dequantization operators for each data format
├── graph/                    # Subgraph construction and adaptation
├── infer_engine/             # Fake quantization inference engine
├── observer/                 # Feature statistics for activations and weights
├── practice/                 # Best-practice configurations
├── quant_service/            # Quantization service that organizes calibration, quantization, and saving flows
├── quantization_algorithm/   # Quantization algorithm knowledge base
├── quantization_format/      # Quantization format knowledge base
├── quantization_schema/      # Quantization schema knowledge base
├── quantizer/                # Weight and activation quantization
├── runner/                   # Quantization flow scheduling
├── train/                    # Training tasks, training hooks, and launchers
└── tune_strategy/            # Tuning strategies
```

Corresponding documentation entries:

- Algorithms: [Quantization Algorithms](../../knowledge_base/quantization_algorithm/README.md)
- DevKit: [DevKit](../../knowledge_base/devkit/README.md)
- Schemas: [Quantization Schemas](../../knowledge_base/quantization_schema/README.md)
- Formats: [Quantization Formats](../../knowledge_base/quantization_format/README.md)

#### `quantization_algorithm/` Directory Structure

```text
quantization_algorithm/   # Quantization algorithm knowledge base, integrating model sensitive layer analysis, outlier suppression, structure quantization, and other algorithms
├── __init__.py
├── base.py                   # Algorithm base classes and processor configuration
├── analysis/                 # Model sensitive layer analysis algorithms
├── anti_outlier/             # Outlier suppression algorithms, such as SmoothQuant
├── quant/                    # Structure quantization algorithms
├── convert/                  # Offline weight conversion algorithms
└── ...                       # Other algorithms, such as QuaRot, sparsification, and FlatQuant
```

#### `quantization_schema/` Directory Structure

```text
quantization_schema/          # Quantization schema knowledge base, describing the quantized structures that replace floating-point structures
├── __init__.py
├── qal/                          # Quantization abstraction layer, defining quantization data types
├── api/                          # Quantization and dequantization interfaces for each data type
├── kernels/                      # Quantization compute kernels
├── const.py                      # Common quantization combinations
├── w8a8_static.py                # W8A8 static quantization schema
├── w8a8_dynamic.py               # W8A8 dynamic quantization schema
└── ...                           # Other quantization schemas
```

#### `quantization_format/` Directory Structure

```text
quantization_format/          # Quantization format knowledge base, defining the save format of quantization results
├── __init__.py
├── base.py                       # Format base classes
├── interface.py                  # Format export protocol
├── registry.py                   # Built-in format registration
├── ascendV1_format/              # AscendV1 save format
├── compressed_tensors_format/    # compressed-tensors save format
├── mindie_format/                # MindIE save format
└── ...                           # Other formats and layout conversions
```

### `infra/` Directory Structure

```text
infra/                                     # Infrastructure, satisfying the external dependency requirements of other components
├── __init__.py
├── dataset_loader/                            # Dataset loading
├── evaluation/                                # Evaluation tool adaptation, such as AISBench
├── io/                                        # JSON and Safetensors read/write
├── logging_analysis_result_displayer.py       # Log-based display of model sensitive layer analysis results
├── vllm_ascend_server.py                      # vLLM-Ascend-based service inference
├── yaml_practice_manager.py                   # YAML-based best practice management
└── ...                                        # Other external dependency adapters, such as tuning plans, accuracy cache, and quantization configuration export
```

### `model/` Directory Structure

```text
model/                        # Model adaptation, satisfying the model adaptation requirements of other components
├── __init__.py
├── base.py                       # Model adaptation base class
├── interface.py                  # Basic model adaptation protocol
├── interface_hub.py              # Model adaptation protocol routing
├── common/                       # Logic shared by multiple models
├── default/                      # Default model adaptation
├── plugin_factory/               # Loads model adaptation as plugins
├── transformers/                 # Loading and adaptation of Transformers models
├── deepseek_v3/                  # Example of a specific model adaptation
└── ...                           # Other model adaptations
```

### `utils/` Directory Structure

```text
utils/                   # Common modules
├── __init__.py
├── patch/                    # External library patches
├── plugin/                   # Plugin mechanism
├── security/                 # Security checks for paths, permissions, and more
├── validation/               # Type and value validation
├── config.py                 # Common configuration loading and management
├── config_map.py             # Configuration mapping
├── exception.py              # Custom exception types
├── exception_decorator.py    # Unified exception decorator
├── logging.py                # Logging
├── timeout.py                # Timeout control
└── ...                       # Other common modules, such as device, distributed, and cache
```
