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

from dataclasses import dataclass
from typing import Any, List, Mapping, Optional, Sequence, Tuple

from msmodelslim.core.train.dataset.label_policy import LabelPolicy


@dataclass(frozen=True, slots=True)
class AnswerOnlyLabelPolicy(LabelPolicy):
    """Supervise only the answer value following the final ``answer:`` marker."""

    tokenizer: Any
    ignore_index: int = -100

    def build_labels(
        self,
        row: Mapping[str, Any],
        text: str,
        input_ids: List[int],
        offset_mapping: Optional[Sequence[Tuple[int, int]]] = None,
        assistant_mask: Optional[Sequence[int]] = None,
    ) -> Optional[List[int]]:
        del assistant_mask
        answer_text = self._resolve_answer_text(row)
        if not answer_text:
            if isinstance(row.get("messages"), list):
                return None
            return list(input_ids)

        marker_start = text.rfind(answer_text)
        if marker_start < 0:
            return None
        colon = answer_text.find(":")
        value_start = marker_start + (colon + 1 if colon >= 0 else 0)
        value_end = marker_start + len(answer_text)
        if value_start >= value_end:
            return None

        if offset_mapping is not None and len(offset_mapping) >= len(input_ids):
            labels = self._labels_from_offsets(input_ids, offset_mapping, value_start, value_end)
            if labels is not None:
                return labels
        return self._labels_from_prefix_alignment(text, input_ids, value_start, value_end)

    @staticmethod
    def _resolve_answer_text(row: Mapping[str, Any]) -> Optional[str]:
        answer_text = row.get("answer_text")
        if isinstance(answer_text, str) and answer_text.strip():
            return answer_text.strip()

        messages = row.get("messages")
        if not isinstance(messages, list):
            return None
        for message in reversed(messages):
            if not isinstance(message, dict) or message.get("role") != "assistant":
                continue
            content = message.get("content")
            if not isinstance(content, str):
                return None
            for line in reversed(content.splitlines()):
                stripped = line.strip()
                if stripped.startswith("answer:"):
                    return stripped
            return None
        return None

    def _labels_from_offsets(
        self,
        input_ids: List[int],
        offset_mapping: Sequence[Tuple[int, int]],
        value_start: int,
        value_end: int,
    ) -> Optional[List[int]]:
        labels = [self.ignore_index] * len(input_ids)
        for index, token_span in enumerate(offset_mapping[: len(input_ids)]):
            if not token_span:
                continue
            token_start, token_end = int(token_span[0]), int(token_span[1])
            if token_end <= token_start:
                continue
            if token_start < value_end and token_end > value_start:
                labels[index] = input_ids[index]
        return labels if any(token != self.ignore_index for token in labels) else None

    def _labels_from_prefix_alignment(
        self,
        text: str,
        input_ids: List[int],
        value_start: int,
        value_end: int,
    ) -> Optional[List[int]]:
        start = self._common_prefix_len(self._encode_ids(text[:value_start]), input_ids)
        end = self._common_prefix_len(self._encode_ids(text[:value_end]), input_ids)
        start = min(start, len(input_ids))
        end = min(end, len(input_ids))
        if start >= end:
            return None
        labels = [self.ignore_index] * len(input_ids)
        labels[start:end] = input_ids[start:end]
        return labels if any(token != self.ignore_index for token in labels) else None

    def _encode_ids(self, text: str) -> List[int]:
        encoded = self.tokenizer(text, add_special_tokens=True)
        raw_ids = encoded.get("input_ids") or []
        if raw_ids and isinstance(raw_ids[0], list):
            raw_ids = raw_ids[0]
        return list(raw_ids)

    @staticmethod
    def _common_prefix_len(left: Sequence[int], right: Sequence[int]) -> int:
        matched = 0
        for left_id, right_id in zip(left, right):
            if left_id != right_id:
                break
            matched += 1
        return matched
