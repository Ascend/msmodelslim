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

from abc import ABC, abstractmethod
from typing import Callable, Mapping

import torch
from torch import nn

from .attention.qkv_rotation import compute_value_rotation
from .common.types import OscarApplication, OscarInfo, OscarRotation


class OscarInterface(ABC):
    """Adapter contract for OSCAR.

    The adapter owns model-specific knowledge: which attention layers to target,
    where OSCAR mount points belong, and how a fitted rotation is installed or folded.
    The processor only executes the returned plans.
    """

    # Plan types hang off the interface so an adapter imports one name only.
    OscarInfo = OscarInfo
    OscarRotation = OscarRotation
    OscarApplication = OscarApplication
    compute_value_rotation = staticmethod(compute_value_rotation)

    @abstractmethod
    def get_oscar_info(self, model: nn.Module, prefix: str = "") -> dict[str, OscarInfo]:
        """Create OSCAR mount points and return one rotation plan per layer.

        Implementations create the mount modules used for observation and rotation;
        the processor only consumes the returned plans.

        Build the plans from :attr:`OscarInfo`, :attr:`OscarRotation` and
        :attr:`OscarApplication` so adapters import only this interface.

        ``required_modules`` are the activation collection points. ``applications``
        describe where each fitted matrix is installed (or folded). ``custom_compute``
        is optional; when omitted, the single-activation default rotation is computed.
        Every application installed online must carry ``module_path`` — the full module
        path used in the export (for example ``model.layers.0.self_attn.q_rot``) — so a
        loader can find its ``FLOAT`` tensor; folded applications only need
        ``fold_target``.
        """
        raise NotImplementedError

    def prepare_fold(
        self,
        model: nn.Module,
        layer_name: str,
        rotations: Mapping[str, torch.Tensor],
        config: OscarInfo,
    ) -> None:
        """Optional model-specific surgery before folding; default is a no-op.

        Args:
            model: Model being processed.
            layer_name: Full name of the attention layer.
            rotations: Computed rotation matrices for this layer.
            config: OSCAR plan for this layer.
        """

    @abstractmethod
    def inject_oscar_placeholders(
        self,
        root_name: str,
        root_module: nn.Module,
        should_inject: Callable[[str], bool],
    ) -> None:
        """Patch the forward of layers prepared by :meth:`get_oscar_info`.

        Mount points are created by ``get_oscar_info``; this method only ensures the
        target forward is patched so the ``*_rot`` modules are called at the OSCAR
        insertion points. ``should_inject`` filters full module names.
        """
        raise NotImplementedError
