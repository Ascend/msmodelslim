#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
-------------------------------------------------------------------------
Copyright (c) 2026 Huawei Technologies Co., Ltd.
msmodelslim is licensed under Mulan PSL v2.
You can use this software according to the terms and conditions of the Mulan PSL v2.
You may obtain a copy of Mulan PSL v2 at:

         http://license.coscl.org.cn/MulanPSL2

THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
See the Mulan PSL v2 for more details.
-------------------------------------------------------------------------
"""

from __future__ import annotations

import re
from fnmatch import fnmatchcase
from typing import Any, Dict, List, Optional, Sequence

from torch import nn

from msmodelslim.utils.exception import SchemaValidateError
from msmodelslim.utils.logging import get_logger

try:
    from transformers.trainer_pt_utils import get_parameter_names
except ImportError:  # pragma: no cover - depends on the installed transformers version
    try:
        from transformers.pytorch_utils import get_parameter_names
    except ImportError:  # pragma: no cover - transformers is a hard runtime dependency
        get_parameter_names = None

_DECAY_FORBIDDEN_NAME_PATTERNS = (
    r"bias",
    r"layernorm",
    r"rmsnorm",
    r"(?:^|\.)norm(?:$|\.)",
    r"_norm(?:$|\.)",
)


def _get_parameter_names_fallback(
    model: nn.Module,
    forbidden_layer_types: Sequence[type[nn.Module]],
    forbidden_layer_names: Optional[Sequence[str]] = None,
) -> List[str]:
    """Local equivalent of ``transformers.get_parameter_names`` for older/newer versions."""
    forbidden_layer_patterns = (
        [re.compile(pattern) for pattern in forbidden_layer_names] if forbidden_layer_names is not None else []
    )
    result: List[str] = []
    for name, child in model.named_children():
        child_params = _get_parameter_names_fallback(
            child,
            forbidden_layer_types,
            forbidden_layer_names,
        )
        result.extend(
            f"{name}.{param_name}"
            for param_name in child_params
            if not isinstance(child, tuple(forbidden_layer_types))
            and not any(pattern.search(f"{name}.{param_name}".lower()) for pattern in forbidden_layer_patterns)
        )
    result.extend(
        name
        for name in model._parameters
        if not any(pattern.search(name.lower()) for pattern in forbidden_layer_patterns)
    )
    return result


def matches_qparam(param_name: str, qparam_names: Sequence[str]) -> bool:
    """参数名是否命中 qparam 命名约定（全等或点分隔后缀匹配）。"""
    return any(param_name == qname or param_name.endswith("." + qname) for qname in qparam_names)


class QParamGroupBuilder:
    """按 qparam 命名约定构建分组优化器参数组。

    Groups:
      - qparam (name endswith ``qparam_names``): ``lr * qparam_lr_scale``, no decay
      - regular decayed params: base lr, ``weight_decay``
      - regular no-decay params (bias / norm): base lr, no decay
    """

    def __init__(
        self,
        qparam_names: Sequence[str],
        qparam_lr_scale: float,
        lr_groups: Optional[Sequence[tuple[Sequence[str], Dict[str, Any]]]] = None,
    ):
        self.qparam_names = tuple(qparam_names)
        self.qparam_lr_scale = float(qparam_lr_scale)
        self.lr_groups = tuple(
            (tuple(str(pattern) for pattern in patterns), dict(values)) for patterns, values in (lr_groups or ())
        )

    def matches(self, param_name: str) -> bool:
        """参数名是否命中本组配置的 qparam 命名约定。"""
        return matches_qparam(param_name, self.qparam_names)

    def build(
        self,
        model: nn.Module,
        *,
        base_lr: float,
        weight_decay: float,
        decay_names: Optional[Sequence[str]] = None,
    ) -> List[Dict[str, Any]]:
        """遍历 ``model`` 可训练参数并产出三组 param groups。"""
        decay_name_set = set(decay_names) if decay_names is not None else self._decay_parameter_names(model)
        qparam_params: List[Any] = []
        decay_params: List[Any] = []
        no_decay_params: List[Any] = []
        custom_groups: List[List[Any]] = [[] for _ in self.lr_groups]
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            if self.matches(name):
                qparam_params.append(param)
                continue
            custom_index = self._match_lr_group(name)
            if custom_index is not None:
                custom_groups[custom_index].append(param)
            elif name in decay_name_set:
                decay_params.append(param)
            else:
                no_decay_params.append(param)

        grouped_parameters: List[Dict[str, Any]] = []
        for (patterns, values), params in zip(self.lr_groups, custom_groups):
            if not params:
                continue
            grouped_parameters.append(
                {
                    "params": params,
                    "lr": float(values.get("lr", base_lr)),
                    "weight_decay": float(values.get("weight_decay", 0.0) or 0.0),
                    "qat_group": "weight",
                    "lr_group": "|".join(patterns),
                }
            )
        if decay_params:
            grouped_parameters.append(
                {
                    "params": decay_params,
                    "lr": base_lr,
                    "weight_decay": weight_decay,
                    "qat_group": "weight",
                }
            )
        if no_decay_params:
            grouped_parameters.append(
                {
                    "params": no_decay_params,
                    "lr": base_lr,
                    "weight_decay": 0.0,
                    "qat_group": "weight",
                }
            )
        if qparam_params:
            grouped_parameters.append(
                {
                    "params": qparam_params,
                    "lr": base_lr * self.qparam_lr_scale,
                    "weight_decay": 0.0,
                    "qat_group": "qparam",
                }
            )
        else:
            get_logger().warning(
                "QParamGroupBuilder: no trainable qparam matched %s; "
                "fake-quant injection may be missing or params are frozen.",
                self.qparam_names,
            )
        if not grouped_parameters:
            raise SchemaValidateError(
                "QParamGroupBuilder found no trainable parameters",
                action="Please check the model requires_grad state before train().",
            )
        return grouped_parameters

    def _match_lr_group(self, param_name: str) -> Optional[int]:
        for index, (patterns, _values) in enumerate(self.lr_groups):
            if any(fnmatchcase(param_name, pattern) for pattern in patterns):
                return index
        return None

    @staticmethod
    def _decay_parameter_names(model: nn.Module) -> List[str]:
        if get_parameter_names is not None:
            return list(get_parameter_names(model, [nn.LayerNorm], _DECAY_FORBIDDEN_NAME_PATTERNS))
        return _get_parameter_names_fallback(model, [nn.LayerNorm], _DECAY_FORBIDDEN_NAME_PATTERNS)


__all__ = ["QParamGroupBuilder", "matches_qparam"]
