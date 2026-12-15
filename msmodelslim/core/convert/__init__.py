#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
-------------------------------------------------------------------------
This file is part of the MindStudio project.
Copyright (c) 2026 Huawei Technologies Co.,Ltd.

MindStudio is licensed under Mulan PSL v2.
You can use this software according to the terms and conditions of the Mulan PSL v2.
You may obtain a copy of Mulan PSL v2 at:

         http://license.coscl.org.cn/MulanPSL2

THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
See the Mulan PSL v2 for more details.
-------------------------------------------------------------------------

Offline weight conversion domain: contracts plus default runtime
(``pipeline`` / ``factory`` / ``impl``). Applications (``app/weight_convert``,
future ``app/qat``) and ``processor/convert`` depend on these APIs.

``ConvertPipeline`` / ``create_convert_pipeline`` are resolved lazily so that
importing lightweight contracts (e.g. ``protocol``) does not pull the full
runtime graph and create circular imports with quantization_schema/format.
"""

from typing import Any

from msmodelslim.core.convert.catalog import (
    DependencyMap,
    PreprocessResult,
    RestoreRule,
    TensorCatalog,
    TensorEntry,
)
from msmodelslim.core.convert.config import (
    ConvertConfig,
    ConvertDefaults,
    ConvertRule,
    ModuleRule,
    ParallelConfig,
    WeightMappingRule,
    WeightOpConfig,
)
from msmodelslim.core.convert.protocol import (
    ConvertContext,
    ICheckpointReader,
    IConvertExecutor,
    IIRTransformProcessor,
    IPreprocessExecutor,
    IRTaskBuilder,
    IVirtualModelTreeBuilder,
)
from msmodelslim.core.convert.edges import RouteConstraints, TransformEdge
from msmodelslim.core.convert.router import IRRouter
from msmodelslim.core.convert.tasks import IRResult, IRTask, RoutedTask
from msmodelslim.core.convert.types import (
    IRKind,
    LossLevel,
    SourceIR,
    TensorRef,
    TensorRole,
)

__all__ = [
    "ConvertConfig",
    "ConvertDefaults",
    "ConvertRule",
    "ModuleRule",
    "ParallelConfig",
    "WeightMappingRule",
    "WeightOpConfig",
    "DependencyMap",
    "PreprocessResult",
    "RestoreRule",
    "TensorCatalog",
    "TensorEntry",
    "ConvertContext",
    "ICheckpointReader",
    "IConvertExecutor",
    "IIRTransformProcessor",
    "IPreprocessExecutor",
    "IRTaskBuilder",
    "IVirtualModelTreeBuilder",
    "RouteConstraints",
    "IRRouter",
    "TransformEdge",
    "IRResult",
    "IRTask",
    "RoutedTask",
    "IRKind",
    "LossLevel",
    "SourceIR",
    "TensorRef",
    "TensorRole",
    "ConvertPipeline",  # pylint: disable=undefined-all-variable
    "create_convert_pipeline",  # pylint: disable=undefined-all-variable
]

_LAZY_ATTRS = {
    "ConvertPipeline": ("msmodelslim.core.convert.pipeline", "ConvertPipeline"),
    "create_convert_pipeline": ("msmodelslim.core.convert.factory", "create_convert_pipeline"),
}


def __getattr__(name: str) -> Any:
    target = _LAZY_ATTRS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    import importlib

    module = importlib.import_module(module_name)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value
