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

from typing import Any, Dict, List, Optional, Sequence

import torch


class TrainDataCollator:
    """Pad causal-LM features while preserving precomputed mask and labels."""

    def __init__(
        self,
        tokenizer: Any = None,
        *,
        pad_token_id: Optional[int] = None,
        label_pad_token_id: int = -100,
    ):
        tokenizer_pad = getattr(tokenizer, "pad_token_id", None) if tokenizer is not None else None
        if pad_token_id is not None:
            resolved_pad = pad_token_id
        elif isinstance(tokenizer_pad, int) and not isinstance(tokenizer_pad, bool):
            resolved_pad = tokenizer_pad
        else:
            resolved_pad = 0
        self.pad_token_id = int(resolved_pad)
        self.label_pad_token_id = int(label_pad_token_id)

    def __call__(self, features: Sequence[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        if not features:
            return {
                "input_ids": torch.empty((0, 0), dtype=torch.long),
                "attention_mask": torch.empty((0, 0), dtype=torch.long),
                "labels": torch.empty((0, 0), dtype=torch.long),
            }

        max_length = max(len(self._tolist(feature.get("input_ids"))) for feature in features)
        input_ids: List[List[int]] = []
        attention_masks: List[List[int]] = []
        labels: List[List[int]] = []
        for feature in features:
            ids = self._tolist(feature.get("input_ids"))
            mask = self._tolist(feature.get("attention_mask"))
            row_labels = self._tolist(feature.get("labels"))
            padding = max_length - len(ids)
            input_ids.append(ids + [self.pad_token_id] * padding)
            attention_masks.append(mask + [0] * padding)
            labels.append(row_labels + [self.label_pad_token_id] * padding)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_masks, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

    @staticmethod
    def _tolist(value: Any) -> List[int]:
        if value is None:
            return []
        if isinstance(value, torch.Tensor):
            return [int(item) for item in value.detach().cpu().tolist()]
        return [int(item) for item in value]
