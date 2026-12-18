#!/usr/bin/env python
# -*- coding: utf-8 -*-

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

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from typing import Optional

from msmodelslim.core.base.protocol import BatchProcessRequest
from msmodelslim.core.graph.adapter_types import AdapterConfig


class PRQuantInterface(ABC):
    """Model adapter capabilities for PRQuant."""

    @abstractmethod
    def get_prquant_subgraph_configs(self) -> list[AdapterConfig]:
        """Describe up-down subgraphs, including the gate projection path for fused subgraphs."""

    def get_prquant_expansion_groups(self) -> Optional[Mapping[str, tuple[Optional[int], set[str]]]]:
        """Map each shared configuration field to its original width and target paths.

        Return None if expanded export is unsupported. A width of None denotes a missing configuration field.
        """
        return None

    def prepare_prquant_subgraphs(self, request: BatchProcessRequest, configs: Sequence[AdapterConfig]) -> None:
        """Optionally validate or prepare the selected subgraphs before PRQuant builds them."""
