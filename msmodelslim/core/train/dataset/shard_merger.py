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
from typing import Any, Optional, Sequence

from datasets import DatasetDict, concatenate_datasets

from msmodelslim.utils.exception import InvalidDatasetError


@dataclass(frozen=True, slots=True)
class ShardMerger:
    """Merge per-rank shards in memory and implement the two eval split paths."""

    seed: int = 42

    def merge(
        self,
        train_shards: Sequence[Any],
        eval_shards: Optional[Sequence[Any]] = None,
        ratio: float = 0.0,
    ) -> DatasetDict:
        train_dataset = self._concatenate(train_shards, "train")
        if eval_shards is not None:
            eval_dataset = self._concatenate(eval_shards, "eval")
            return DatasetDict({"train": train_dataset, "eval": eval_dataset})

        if ratio <= 0.0:
            return DatasetDict({"train": train_dataset})

        shuffled = train_dataset.shuffle(seed=self.seed)
        total = len(shuffled)
        if total < 2:
            raise InvalidDatasetError(
                f"Need at least 2 samples to split by ratio_eval_samples={ratio}",
                action="Provide more samples or set ratio_eval_samples to 0.",
            )
        eval_size = max(1, int(round(total * float(ratio))))
        eval_size = min(eval_size, total - 1)
        split_index = total - eval_size
        return DatasetDict(
            {
                "train": shuffled.select(range(split_index)),
                "eval": shuffled.select(range(split_index, total)),
            }
        )

    @staticmethod
    def _concatenate(shards: Sequence[Any], split_name: str) -> Any:
        non_empty = [shard for shard in shards if shard is not None and len(shard) > 0]
        if not non_empty:
            raise InvalidDatasetError(
                f"No usable {split_name} samples after tokenize",
                action="Please provide rows with a text column or a chat 'messages' list.",
            )
        if len(non_empty) == 1:
            return non_empty[0]
        return concatenate_datasets(non_empty)
