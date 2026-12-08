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

import os
import shutil
from pathlib import Path
from typing import Any, Iterable, List, Mapping


class DatasetCacheWriter:
    """Persist per-rank tokenized shards and the final DatasetDict cache."""

    def save_shard(
        self,
        path: str | Path,
        rank: int,
        rows: Iterable[Mapping[str, Any]],
        split_name: str = "train",
    ) -> None:
        from datasets import Dataset, Features, Sequence, Value

        cache_path = Path(path)
        shard_path = cache_path / "temp" / f"rank_{int(rank)}" / split_name
        if shard_path.exists():
            shutil.rmtree(shard_path)
        shard_path.parent.mkdir(parents=True, exist_ok=True)
        features = Features(
            {
                "input_ids": Sequence(Value("int32")),
                "attention_mask": Sequence(Value("int32")),
                "labels": Sequence(Value("int64")),
            }
        )
        materialized = [dict(row) for row in rows]
        if materialized:
            dataset = Dataset.from_list(materialized, features=features)
        else:
            dataset = Dataset.from_dict({name: [] for name in features}, features=features)
        dataset.save_to_disk(str(shard_path))

    def load_shards(self, path: str | Path, split_name: str = "train") -> List[Any]:
        from datasets import load_from_disk

        temp_path = Path(path) / "temp"
        shards: List[Any] = []
        if not temp_path.is_dir():
            return shards
        rank_dirs = sorted(
            (item for item in temp_path.iterdir() if item.is_dir() and item.name.startswith("rank_")),
            key=self._rank_order,
        )
        for rank_dir in rank_dirs:
            shard_path = rank_dir / split_name
            if shard_path.is_dir():
                try:
                    shards.append(load_from_disk(str(shard_path)))
                except IndexError:
                    # datasets 5.x cannot reload an empty Dataset saved with
                    # Features: the on-disk directory has no Arrow table.
                    shards.append(self._empty_dataset())
        return shards

    @staticmethod
    def _empty_dataset():
        from datasets import Dataset, Features, Sequence, Value

        features = Features(
            {
                "input_ids": Sequence(Value("int32")),
                "attention_mask": Sequence(Value("int32")),
                "labels": Sequence(Value("int64")),
            }
        )
        return Dataset.from_dict({name: [] for name in features}, features=features)

    def save(self, path: str | Path, dataset: Any) -> None:
        cache_path = Path(path)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        staging_path = cache_path.with_name(f"{cache_path.name}.tmp-{os.getpid()}")
        if staging_path.exists():
            shutil.rmtree(staging_path)
        dataset.save_to_disk(str(staging_path))
        if cache_path.exists():
            shutil.rmtree(cache_path)
        os.replace(staging_path, cache_path)
        self.cleanup_temp(cache_path)

    @staticmethod
    def cleanup_temp(path: str | Path) -> None:
        temp_path = Path(path) / "temp"
        if temp_path.exists():
            shutil.rmtree(temp_path, ignore_errors=True)

    @staticmethod
    def _rank_order(path: Path) -> int:
        try:
            return int(path.name.rsplit("_", 1)[1])
        except (IndexError, ValueError):
            return 0
