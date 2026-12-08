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

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping

from msmodelslim.utils.exception import InvalidDatasetError


class TrainJsonlDatasetLoader:
    """Read json/jsonl training rows, returning only the current rank's shard."""

    def load(self, path: str, rank: int = 0, world_size: int = 1) -> List[Dict[str, Any]]:
        rank, world_size = self._validate_shard(rank, world_size)
        file_path = Path(path).expanduser()
        if not file_path.is_file():
            raise InvalidDatasetError(
                f"Training dataset is not a readable file: {path}",
                action="Please provide an existing json/jsonl file in dataset.train_path/eval_path.",
            )

        suffix = file_path.suffix.lower()
        if suffix in (".jsonl", ".ndjson"):
            payloads = self._load_jsonl_shard(file_path, rank, world_size)
        elif suffix == ".json":
            payloads = self._load_json_file(file_path, rank, world_size)
        else:
            payloads = self._load_jsonl_shard(file_path, rank, world_size)

        rows = [self._normalize_row(payload, file_path) for payload in payloads]
        if not rows and world_size == 1:
            raise InvalidDatasetError(
                f"No samples loaded from {path} for rank {rank}/{world_size}",
                action="Ensure the json/jsonl file contains at least one sample and world_size is valid.",
            )
        return rows

    @staticmethod
    def _validate_shard(rank: int, world_size: int) -> tuple[int, int]:
        rank = int(rank)
        world_size = int(world_size)
        if world_size < 1:
            raise InvalidDatasetError(
                f"world_size must be at least 1, got {world_size}",
                action="Please pass the actual distributed world size to TrainJsonlDatasetLoader.",
            )
        if rank < 0 or rank >= world_size:
            raise InvalidDatasetError(
                f"rank must be in [0, {world_size}), got {rank}",
                action="Please pass the current process index as rank.",
            )
        return rank, world_size

    def _load_jsonl_shard(self, path: Path, rank: int, world_size: int) -> List[Any]:
        if world_size == 1:
            with path.open("rb") as handle:
                return self._decode_lines(handle)

        size = path.stat().st_size
        start = size * rank // world_size
        end = size * (rank + 1) // world_size
        payloads: List[Any] = []
        with path.open("rb") as handle:
            if rank > 0:
                handle.seek(start - 1)
                if handle.read(1) != b"\n":
                    handle.readline()
            else:
                handle.seek(0)
            while handle.tell() < end:
                line = handle.readline()
                if not line:
                    break
                line = line.strip()
                if line:
                    payloads.append(self._decode_line(line, path))
        return payloads

    @staticmethod
    def _decode_lines(handle: Iterable[bytes]) -> List[Any]:
        payloads: List[Any] = []
        for line in handle:
            line = line.strip()
            if line:
                payloads.append(json.loads(line.decode("utf-8-sig")))
        return payloads

    @staticmethod
    def _decode_line(line: bytes, path: Path) -> Any:
        try:
            return json.loads(line.decode("utf-8-sig"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise InvalidDatasetError(
                f"Invalid JSON line in {path}: {line[:120]!r}",
                action="Please ensure every non-empty line is a complete JSON value.",
            ) from exc

    def _load_json_file(self, path: Path, rank: int, world_size: int) -> List[Any]:
        with path.open("r", encoding="utf-8-sig") as handle:
            first = handle.read(1)
            while first.isspace():
                first = handle.read(1)
        if first != "[":
            return self._load_jsonl_shard(path, rank, world_size)

        try:
            with path.open("r", encoding="utf-8-sig") as handle:
                payload = json.load(handle)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise InvalidDatasetError(
                f"Invalid JSON array in {path}",
                action="Please ensure the file is a valid JSON array or JSONL file.",
            ) from exc
        if not isinstance(payload, list):
            raise InvalidDatasetError(
                f"Expected a JSON array in {path}",
                action="Please wrap the training samples in a JSON array.",
            )
        start = len(payload) * rank // world_size
        end = len(payload) * (rank + 1) // world_size
        return payload[start:end]

    @staticmethod
    def _normalize_row(payload: Any, path: Path) -> Dict[str, Any]:
        if isinstance(payload, Mapping):
            return dict(payload)
        if isinstance(payload, str):
            return {"text": payload}
        raise InvalidDatasetError(
            f"Unsupported sample type in {path}: {type(payload).__name__}",
            action="Each sample must be a JSON object or a bare string.",
        )
