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
"""

from typing import Dict, Set

import torch
from torch import nn
from torch.utils.hooks import RemovableHandle

from msmodelslim.core.base.protocol import BatchProcessRequest
from msmodelslim.core.quantization_algorithm.quarot.common.quarot_utils import rotate_linear
from msmodelslim.utils.exception import SchemaValidateError, UnsupportedError
from msmodelslim.utils.logging import get_logger

from ..interface import OscarInterface
from ..common.observer import ActivationObserver
from ..common.types import OscarApplication, OscarInfo


class AttentionOscarProcessor:
    """Execute OscarInfo plans for all attention layers in the current request."""

    def __init__(
        self,
        model: nn.Module,
        adapter: OscarInterface,
        include: Set[str],
        exclude: Set[str],
    ):
        self.model = model
        self.adapter = adapter
        self.include = include
        self.exclude = exclude
        self._fitted = 0
        self._seen = 0
        self._configs: Dict[str, OscarInfo] = {}
        self._probe_observers: Dict[tuple[str, nn.Module], tuple[ActivationObserver, RemovableHandle]] = {}

    def _filter(self, configs: Dict[str, OscarInfo]) -> Dict[str, OscarInfo]:
        return {name: cfg for name, cfg in configs.items() if name in self.include and name not in self.exclude}

    @staticmethod
    def _replace_module(model: nn.Module, target: str, module: nn.Module) -> None:
        parent_name, _, child_name = target.rpartition(".")
        if not parent_name:
            raise SchemaValidateError(
                f"OSCAR target must be a full module path, got {target!r}",
                action="Use a path like model.layers.0.self_attn.q_rot",
            )
        parent = model.get_submodule(parent_name)
        if hasattr(parent, child_name):
            delattr(parent, child_name)
        parent.add_module(child_name, module)

    def preprocess(self, request: BatchProcessRequest) -> None:
        def _should_inject(name: str) -> bool:
            return name in self.include and name not in self.exclude

        configs = self._filter(self.adapter.get_oscar_info(request.module, request.name))
        self.adapter.inject_oscar_placeholders(request.name, request.module, _should_inject)
        for attention_name, config in configs.items():
            for index, module in enumerate(config.collect_modules()):
                label = f"observation_{index}"
                observer = ActivationObserver({label}, config.max_tokens)
                hook = module.register_forward_pre_hook(
                    lambda _module, args, _observer=observer, _name=label: _observer(**{_name: args[0]})
                )
                self._probe_observers[(attention_name, module)] = (observer, hook)

        if configs:
            self._seen += len(configs)
        self._configs = configs

    def postprocess(self, request: BatchProcessRequest) -> None:
        for attention_name, config in self._configs.items():
            observed = {}
            for (owner, module), (observer, hook) in list(self._probe_observers.items()):
                if owner != attention_name:
                    continue
                hook.remove()
                self._probe_observers.pop((owner, module), None)
                observed.update({module: next(iter(observer.finish().values()))})
            if not observed:
                continue
            matrices = [rotation.compute(observed) for rotation in config.rotations]
            self.adapter.prepare_fold(self.model, attention_name, {str(i): m for i, m in enumerate(matrices)}, config)
            for rotation, matrix in zip(config.rotations, matrices):
                for application in rotation.applications:
                    self._apply_application(application, matrix)
            self._fitted += 1
            get_logger().info("OSCAR fitted %s: matrices=%s", attention_name, list(matrices))
        self._configs = {}

    def _apply_application(self, application: OscarApplication, matrix: torch.Tensor) -> None:
        if application.fold_target is not None:
            linear = application.fold_target
            if not isinstance(linear, nn.Linear):
                raise UnsupportedError(f"OSCAR fold target {linear!r} is not nn.Linear")
            fold_matrix = matrix.transpose(0, 1) if application.transpose else matrix
            rotate_linear(linear, fold_matrix, right_rotate=(application.fold_side == "right"))
            return
        module_path = application.module_path
        stored = matrix if application.transpose else matrix.transpose(0, 1)
        self._replace_module(self.model, module_path, _wrap_online_rotation(module_path, stored))

    def post_run(self) -> None:
        if self._seen and not self._fitted:
            raise UnsupportedError(
                "OSCAR processed attention layers but fitted 0 rotations",
                action="Check get_oscar_info()/layer instantiation order.",
            )


def _wrap_online_rotation(target: str, matrix: torch.Tensor) -> nn.Module:
    from msmodelslim.core.quantization_schema.quarot import OnlineRotationInfo, OnlineRotationWrapper, RotationType

    info = OnlineRotationInfo(
        rotation_matrix=matrix,
        rotation_type=RotationType.REPLACE,
        layer_name=target.rsplit(".", 1)[-1],
    )
    return OnlineRotationWrapper(nn.Identity(), target.rsplit(".", 1)[-1], info)
