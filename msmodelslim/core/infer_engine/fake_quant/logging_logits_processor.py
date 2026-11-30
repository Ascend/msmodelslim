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
# pylint: disable=no-name-in-module

import json
import math
import re
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.distributed as dist

from msmodelslim.utils.logging import get_logger

_TOP_K = 5  # top-k candidates printed per step
_DECODE_OPTIONS = {
    "clean_up_tokenization_spaces": False
}  # transformers-only post-processing; leaving it on collapses " ." to "."


def _non_finite_label(value: float) -> str:
    """JSON-safe marker for a non-finite float, so inf/nan stay visible."""
    if math.isnan(value):
        return "nan"
    return "inf" if value > 0 else "-inf"


def _multi_card_tag() -> str:
    try:
        if not dist.is_initialized() or dist.get_world_size() <= 1:
            return ""
        device = torch.npu.current_device()
    except (AttributeError, RuntimeError):  # no torch.npu, or device not initialized
        return ""
    return f"(rank={dist.get_rank()},device={device})"


_BYTE_FALLBACK_PATTERN = re.compile(r"^<0x([0-9A-Fa-f]{2})>$")


def _build_byte_decoder() -> Dict[str, int]:
    """printable stand-in char -> original byte."""
    byte_ids = (
        list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    )
    unicode_ids = list(byte_ids)
    extra = 0
    for byte_id in range(256):
        if byte_id not in byte_ids:
            byte_ids.append(byte_id)
            unicode_ids.append(256 + extra)
            extra += 1
    return {chr(unicode_id): byte_id for byte_id, unicode_id in zip(byte_ids, unicode_ids)}


_BYTE_DECODER = _build_byte_decoder()


class LoggingLogitsProcessor:
    """Read-only ``LogitsProcessor`` printing each step's top-k logits as JSON.

    Each step emits ``Fake-quant logits sample[i] step[t]:`` followed by a
    ``{"logprobs": {"content": [...]}}`` envelope. When ``eos_token_ids`` is given,
    logging stops after the step that selects the first EOS (``disable_eos`` keeps
    decoding, but those steps are discarded and stay silent).
    """

    def __init__(
        self,
        sample_idx: int,
        tokenizer: Any = None,
        topk: int = _TOP_K,
        eos_token_ids: Optional[set] = None,
    ) -> None:
        self._sample_number = sample_idx + 1  # 1-based number, same as the result lines
        self._tag = _multi_card_tag()
        self._step = 0
        self._topk = topk
        self._tokenizer = tokenizer
        self._decode_kwargs: Dict[str, Any] = dict(_DECODE_OPTIONS)
        self._backend = self._backend_config(tokenizer)
        self._space_marker = self._detect_space_marker(self._backend)
        self._eos_ids = set(eos_token_ids) if eos_token_ids else None
        self._eos_logged = False

    def __call__(self, input_ids: Any, scores: torch.Tensor) -> torch.Tensor:
        assert scores.shape[0] == 1, (  # nosec
            f"LoggingLogitsProcessor expects batch=1 (one sample per generate call), got batch={scores.shape[0]}"
        )
        if self._eos_logged:  # past the first EOS: decoding continues (disable_eos), logging stops
            return scores
        self._log_step(scores[0])
        return scores  # read-only: do not alter decoding

    # ------------------------------------------------------------------ logging

    def _log_step(self, logits_1d: torch.Tensor) -> None:
        content = self._build_content(logits_1d)
        get_logger().debug(
            "Fake-quant logits sample[%d] step[%d]%s:%s",
            self._sample_number,
            self._step,
            self._tag,
            "\n" + self._render_envelope(content),
        )
        if self._eos_ids is not None and content["token_id"] in self._eos_ids:
            self._eos_logged = True
        self._step += 1

    def _build_content(self, logits_1d: torch.Tensor) -> Dict[str, Any]:
        ids, logits, logprobs = self._topk_entries(logits_1d, self._topk)
        entries = [
            self._build_entry(token_id, logit, logprob) for token_id, logit, logprob in zip(ids, logits, logprobs)
        ]
        content = dict(entries[0])
        content["top_logprobs"] = entries
        return content

    def _topk_entries(self, logits_1d: torch.Tensor, topk: int) -> Tuple[List[int], List[float], List[float]]:
        """Device-side top-k + float32 ``log_softmax``; only k scalars/ids reach the host."""
        logits = logits_1d.detach().float()
        k = min(topk, logits.numel())
        top_values, top_ids = torch.topk(logits, k)
        logsumexp = torch.logsumexp(logits, dim=-1)
        ids = [int(i) for i in top_ids.cpu().tolist()]
        values = [float(v) for v in top_values.cpu().tolist()]
        logprobs = [float(v) for v in (top_values - logsumexp).cpu().tolist()]
        return ids, values, logprobs

    def _build_entry(self, token_id: int, logit: float, logprob: float) -> Dict[str, Any]:
        """One ``ChatCompletionLogProb``-shaped entry, core fields first."""
        text, token_bytes = self._render_token(token_id)
        logit = float(logit)
        logprob = float(logprob)
        if math.isfinite(logprob):
            logprob_value: Any = round(logprob, 4)
            prob_value: Any = round(float(math.exp(logprob)), 4)
        else:
            logprob_value = _non_finite_label(logprob)
            prob_value = None
        logit_value: Any = round(logit, 4) if math.isfinite(logit) else _non_finite_label(logit)
        return {
            "token": text,
            "logprob": logprob_value,
            "bytes": token_bytes if token_bytes is not None else list(text.encode("utf-8", errors="replace")),
            "token_id": int(token_id),
            "logit": logit_value,
            "prob": prob_value,
        }

    def _render_envelope(self, content: Dict[str, Any]) -> str:
        """Pretty-print one step as a ``logprobs`` envelope; candidates stay inline."""
        entry = dict(content)
        candidates = entry.pop("top_logprobs")
        lines = ["{", '  "logprobs": {', '    "content": [', "      {"]
        for key, value in entry.items():
            lines.append(f'        "{key}": {json.dumps(value, ensure_ascii=False)},')
        lines.append('        "top_logprobs": [')
        for idx, candidate in enumerate(candidates):
            suffix = "," if idx < len(candidates) - 1 else ""
            lines.append(f"          {json.dumps(candidate, ensure_ascii=False)}{suffix}")
        lines.extend(["        ]", "      }", "    ]", "  }", "}"])
        return "\n".join(lines)

    # ------------------------------------------------------------------ tokenizer probing

    @staticmethod
    def _backend_config(tokenizer: Any) -> Optional[Dict[str, Any]]:
        """Parsed ``tokenizer.json`` of the Rust backend, or ``None`` when unavailable."""
        backend = getattr(tokenizer, "backend_tokenizer", None)
        if backend is None:
            return None
        try:
            config = json.loads(backend.to_str())
        except Exception:  # pylint: disable=broad-except
            return None
        return config if isinstance(config, dict) else None

    @staticmethod
    def _detect_space_marker(config: Optional[Dict[str, Any]]) -> Optional[str]:
        """Return the Metaspace marker; ByteLevel/BERT tokenizers return ``None``."""
        if not config:
            return None
        pre = config.get("pre_tokenizer") or {}
        pre_type = pre.get("type")
        if pre_type == "Metaspace":
            return pre.get("replacement", "▁")
        if pre_type == "Sequence":
            for sub in pre.get("pretokenizers", []):
                if sub.get("type") == "Metaspace":
                    return sub.get("replacement", "▁")
        return None

    # ------------------------------------------------------------------ decoding

    def _decode_ids(self, ids: List[int]) -> str:
        """Single decode entry point, so every call shares one cleanup policy."""
        if self._decode_kwargs:
            try:
                return self._tokenizer.decode(ids, **self._decode_kwargs)
            except TypeError:
                self._decode_kwargs = {}  # backend that rejects the option
        return self._tokenizer.decode(ids)

    def _render_token(self, token_id: int) -> Tuple[str, Optional[List[int]]]:
        """(text, real bytes) for one token, so the two always describe the same thing."""
        if self._tokenizer is None:
            return f"token_id:{token_id}", None
        text = self._decode_ids([token_id])
        if text.endswith("\ufffd"):
            raw_bytes = self._token_bytes(token_id)
            if raw_bytes:
                return "".join(f"<0x{byte:02X}>" for byte in raw_bytes), raw_bytes
            entry = self._vocab_entry(token_id)
            return (entry, None) if entry else (f"token_id:{token_id}", None)
        if not text:
            entry = self._vocab_entry(token_id)
            return (entry, None) if entry is not None else (f"token_id:{token_id}", None)
        if self._space_marker is not None:
            text = self._restore_leading_spaces(token_id, text)
        return text, None

    def _vocab_entry(self, token_id: int) -> Optional[str]:
        """Raw vocabulary entry (``Ġuser``, ``▁用户``, ``<0xE4>``); ``None`` if unknown."""
        try:
            raw_ids = self._tokenizer.convert_ids_to_tokens([token_id])
        except (AttributeError, TypeError):
            return None
        if not raw_ids:
            return None
        raw = raw_ids[0]
        return raw if isinstance(raw, str) else None

    def _token_bytes(self, token_id: int) -> Optional[List[int]]:
        """Real bytes behind a token that failed to decode; ``None`` when unrecoverable."""
        raw = self._vocab_entry(token_id)
        if not raw:
            return None
        match = _BYTE_FALLBACK_PATTERN.match(raw)
        if match:
            return [int(match.group(1), 16)]
        if all(ch in _BYTE_DECODER for ch in raw):
            return [_BYTE_DECODER[ch] for ch in raw]
        return None

    def _restore_leading_spaces(self, token_id: int, text: str) -> str:
        """Put back the leading spaces SentencePiece drops when decoding one token alone."""
        raw = self._vocab_entry(token_id)
        if not raw:
            return text
        num_markers = 0
        for ch in raw:
            if ch != self._space_marker:
                break
            num_markers += 1
        if not num_markers:
            return text
        existing = len(text) - len(text.lstrip(" "))
        missing = num_markers - existing
        return " " * missing + text if missing > 0 else text
