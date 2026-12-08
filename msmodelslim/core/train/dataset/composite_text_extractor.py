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
from typing import Any, List, Mapping, Optional, Tuple

from msmodelslim.core.train.dataset.text_extractor import TextExtractor
from msmodelslim.utils.logging import get_logger

_TEXT_KEYS = ("text", "inputs_pretokenized", "prompt", "content")


@dataclass(frozen=True, slots=True)
class ChatMessageTextExtractor:
    """Render ``messages`` through the tokenizer chat template."""

    tokenizer: Any

    def extract(self, row: Mapping[str, Any]) -> Optional[str]:
        messages = row.get("messages")
        if not isinstance(messages, list) or not messages:
            return None

        rendered = self._render_chat(messages)
        if rendered:
            return rendered

        parts = [
            message["content"]
            for message in messages
            if isinstance(message, dict) and isinstance(message.get("content"), str) and message["content"]
        ]
        return "\n".join(parts) if parts else None

    def _render_chat(self, messages: List[Any]) -> Optional[str]:
        """Render chat messages while keeping model-specific thinking blocks disabled."""
        apply_template = getattr(self.tokenizer, "apply_chat_template", None)
        if not callable(apply_template):
            return None
        kwargs = {
            "tokenize": False,
            "add_generation_prompt": False,
            "enable_thinking": False,
        }
        try:
            rendered = apply_template(messages, **kwargs)
        except TypeError:
            kwargs.pop("enable_thinking", None)
            try:
                rendered = apply_template(messages, **kwargs)
            except Exception as exc:
                get_logger().debug("apply_chat_template failed, falling back: %s", exc)
                return None
        except Exception as exc:
            get_logger().debug("apply_chat_template failed, falling back: %s", exc)
            return None
        if isinstance(rendered, str) and rendered.strip():
            return rendered
        return None


@dataclass(frozen=True, slots=True)
class KeyTextExtractor:
    """Use the first non-empty string field from a configured key priority."""

    keys: Tuple[str, ...] = _TEXT_KEYS

    def extract(self, row: Mapping[str, Any]) -> Optional[str]:
        for key in self.keys:
            value = row.get(key)
            if isinstance(value, str) and value.strip():
                return value
        return None


@dataclass(frozen=True, slots=True)
class SingleColumnTextExtractor:
    """Support JSON loaders that expose a row as one bare string column."""

    def extract(self, row: Mapping[str, Any]) -> Optional[str]:
        if len(row) != 1:
            return None
        only = next(iter(row.values()))
        if isinstance(only, str) and only.strip():
            return only
        return None


@dataclass(frozen=True, slots=True)
class CompositeTextExtractor:
    """Apply extractor strategies in order and return the first non-empty result."""

    extractors: Tuple[TextExtractor, ...]

    def extract(self, row: Mapping[str, Any]) -> Optional[str]:
        for extractor in self.extractors:
            text = extractor.extract(row)
            if text:
                return text
        return None
