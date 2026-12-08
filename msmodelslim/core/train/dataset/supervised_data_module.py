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
from typing import Any, Optional

from msmodelslim.core.train.dataset.train_data_collator import TrainDataCollator


@dataclass(frozen=True, slots=True)
class SupervisedDataModule:
    """The train/eval datasets and collator consumed by a supervised trainer."""

    train_dataset: Any
    eval_dataset: Optional[Any]
    data_collator: TrainDataCollator

    @classmethod
    def from_builder(cls, builder: Any, tokenizer: Any = None) -> "SupervisedDataModule":
        train_dataset, eval_dataset = builder.build()
        return cls.from_datasets(train_dataset, eval_dataset, tokenizer=tokenizer)

    @classmethod
    def from_datasets(
        cls,
        train_dataset: Any,
        eval_dataset: Optional[Any],
        tokenizer: Any = None,
    ) -> "SupervisedDataModule":
        return cls(
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            data_collator=TrainDataCollator(tokenizer),
        )
