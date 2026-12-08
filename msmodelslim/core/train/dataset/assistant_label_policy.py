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

_IM_END_TOKEN = "<|im_end|>"  # nosec B105


@dataclass(frozen=True, slots=True)
class AssistantLabelPolicy:
    """Supervise every assistant-content token and ignore prompt/template tokens."""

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
        messages = row.get("messages")
        if not isinstance(messages, list) or not messages:
            return list(input_ids)

        if assistant_mask is not None:
            labels = self._labels_from_mask(input_ids, assistant_mask)
            if labels is not None:
                return labels

        spans = self._assistant_char_spans(messages, text)
        if spans:
            if offset_mapping is not None and len(offset_mapping) >= len(input_ids):
                labels = self._labels_from_offsets(input_ids, offset_mapping, spans)
                if labels is not None:
                    return labels

            mask = self._assistant_mask_from_chat_template(messages, input_ids)
            if mask is not None:
                labels = self._labels_from_mask(input_ids, mask)
                if labels is not None:
                    return labels

            return self._labels_from_prefix_alignment(text, input_ids, spans)

        mask = self._assistant_mask_from_chat_template(messages, input_ids)
        if mask is not None:
            labels = self._labels_from_mask(input_ids, mask)
            if labels is not None:
                return labels
        return None

    @staticmethod
    def _assistant_char_spans(messages: Sequence[Any], text: str) -> List[Tuple[int, int]]:
        spans: List[Tuple[int, int]] = []
        cursor = 0
        for message in messages:
            if not isinstance(message, dict) or message.get("role") != "assistant":
                continue
            content = message.get("content")
            if not isinstance(content, str) or not content:
                continue
            role_marker = text.find("assistant", cursor)
            search_start = role_marker + len("assistant") if role_marker >= 0 else cursor
            start = text.find(content, search_start)
            if start < 0:
                start = text.find(content, cursor)
            if start < 0:
                stripped = content.strip()
                if not stripped:
                    continue
                start = text.find(stripped, search_start)
                if start < 0:
                    start = text.find(stripped, cursor)
                content = stripped
            if start < 0:
                continue
            end = start + len(content)
            end = AssistantLabelPolicy._include_trailing_stop_token(text, end)
            spans.append((start, end))
            cursor = end
        return spans

    @staticmethod
    def _include_trailing_stop_token(text: str, end: int) -> int:
        """Absorb the assistant turn's closing ``<|im_end|>`` into the span.

        ``apply_chat_template(add_generation_prompt=False)`` renders
        ``...<assistant content><|im_end|>``.  The content span alone excludes
        the stop token, so the model never learns to end its turn and free
        generation loops on the final answer line.
        """
        cursor = end
        while cursor < len(text) and text[cursor] in " \t\r\n":
            cursor += 1
        if text.startswith(_IM_END_TOKEN, cursor):
            return cursor + len(_IM_END_TOKEN)
        return end

    def _labels_from_offsets(
        self,
        input_ids: List[int],
        offset_mapping: Sequence[Tuple[int, int]],
        spans: Sequence[Tuple[int, int]],
    ) -> Optional[List[int]]:
        labels = [self.ignore_index] * len(input_ids)
        for index, token_span in enumerate(offset_mapping[: len(input_ids)]):
            if not token_span:
                continue
            token_start, token_end = int(token_span[0]), int(token_span[1])
            if token_end <= token_start:
                continue
            if any(token_start < span_end and token_end > span_start for span_start, span_end in spans):
                labels[index] = input_ids[index]
        return labels if any(token != self.ignore_index for token in labels) else None

    def _assistant_mask_from_chat_template(self, messages: Sequence[Any], input_ids: List[int]) -> Optional[List[int]]:
        apply_template = getattr(self.tokenizer, "apply_chat_template", None)
        if not callable(apply_template):
            return None
        chat_template = getattr(self.tokenizer, "chat_template", None)
        if isinstance(chat_template, str) and "{% generation %}" not in chat_template:
            return None
        kwargs = {
            "tokenize": True,
            "add_generation_prompt": False,
            "return_assistant_tokens_mask": True,
            "return_dict": True,
            "enable_thinking": False,
        }
        try:
            encoded = apply_template(messages, **kwargs)
        except TypeError:
            kwargs.pop("enable_thinking", None)
            try:
                encoded = apply_template(messages, **kwargs)
            except Exception:
                return None
        except Exception:
            return None
        if not isinstance(encoded, Mapping):
            return None
        template_ids = list(encoded.get("input_ids") or [])
        mask = encoded.get("assistant_masks")
        if mask is None:
            mask = encoded.get("assistant_tokens_mask")
        if not template_ids or mask is None:
            return None
        mask = list(mask)
        common = self._common_prefix_len(template_ids, input_ids)
        if common == 0:
            return None
        return [int(value) for value in mask[:common]]

    def _labels_from_mask(self, input_ids: List[int], mask: Sequence[int]) -> Optional[List[int]]:
        labels = [self.ignore_index] * len(input_ids)
        for index in range(min(len(input_ids), len(mask))):
            if int(mask[index]):
                labels[index] = input_ids[index]
        return labels if any(token != self.ignore_index for token in labels) else None

    def _labels_from_prefix_alignment(
        self,
        text: str,
        input_ids: List[int],
        spans: Sequence[Tuple[int, int]],
    ) -> Optional[List[int]]:
        labels = [self.ignore_index] * len(input_ids)
        for char_start, char_end in spans:
            start = self._common_prefix_len(self._encode_ids(text[:char_start]), input_ids)
            end = self._common_prefix_len(self._encode_ids(text[:char_end]), input_ids)
            start = min(start, len(input_ids))
            end = min(end, len(input_ids))
            if start < end:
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
