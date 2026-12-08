# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# msmodelslim is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, List, Mapping, Optional, Sequence, Tuple


class LabelPolicy(ABC):
    """Build causal-LM labels from one already-tokenized training row."""

    @abstractmethod
    def build_labels(
        self,
        row: Mapping[str, Any],
        text: str,
        input_ids: List[int],
        offset_mapping: Optional[Sequence[Tuple[int, int]]] = None,
        assistant_mask: Optional[Sequence[int]] = None,
    ) -> Optional[List[int]]: ...
