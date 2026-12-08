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

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, Optional

from msmodelslim.core.train.dataset.train_dataset_config import TrainDatasetConfig


class DatasetCacheKey:
    """Compute the tokenized-dataset cache directory without touching disk."""

    @classmethod
    def build(
        cls,
        config: TrainDatasetConfig,
        tokenizer: Any,
        max_length: int,
        cache_root: Optional[str | Path] = None,
    ) -> Path:
        root = Path(cache_root) if cache_root is not None else Path.cwd() / ".dataset_cache" / "tokenized"
        fingerprint = {
            "tokenizer": cls._tokenizer_fingerprint(tokenizer),
            "model_max_length": int(max_length),
            "label_mode": config.label_mode,
            "train_path": cls._file_signature(config.train_path),
            "eval_path": cls._file_signature(config.eval_path) if config.eval_path else None,
            "ratio_eval_samples": float(config.ratio_eval_samples),
        }
        digest = hashlib.sha1(
            json.dumps(fingerprint, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8"),
            usedforsecurity=False,
        ).hexdigest()[:12]
        tokenizer_name = cls._safe_name(type(tokenizer).__name__)
        return root / f"qat_{tokenizer_name}_{digest}"

    @classmethod
    def _tokenizer_fingerprint(cls, tokenizer: Any) -> Dict[str, Any]:
        attributes = (
            "vocab_size",
            "model_max_length",
            "bos_token_id",
            "eos_token_id",
            "pad_token_id",
            "unk_token_id",
            "name_or_path",
        )
        fingerprint = {
            "class": f"{type(tokenizer).__module__}.{type(tokenizer).__qualname__}",
            "attributes": {name: cls._json_value(getattr(tokenizer, name, None)) for name in attributes},
        }
        chat_template = getattr(tokenizer, "chat_template", None)
        if chat_template is not None:
            fingerprint["chat_template"] = hashlib.sha1(
                str(chat_template).encode("utf-8"), usedforsecurity=False
            ).hexdigest()
        return fingerprint

    @staticmethod
    def _file_signature(path: Optional[str]) -> Optional[Dict[str, Any]]:
        if not path:
            return None
        absolute = os.path.abspath(os.path.expanduser(str(path)))
        stat = os.stat(absolute)
        return {"path": absolute, "size": int(stat.st_size), "mtime_ns": int(stat.st_mtime_ns)}

    @staticmethod
    def _json_value(value: Any) -> Any:
        if value is None or isinstance(value, (bool, int, float, str)):
            return value
        if isinstance(value, (list, tuple)):
            return [DatasetCacheKey._json_value(item) for item in value]
        return str(value)

    @staticmethod
    def _safe_name(value: str) -> str:
        return "".join(char if char.isalnum() or char in "_-" else "_" for char in value) or "tokenizer"
