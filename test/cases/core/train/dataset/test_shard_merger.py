#!/usr/bin/env python
# -*- coding: UTF-8 -*-

import pytest
from datasets import Dataset

from msmodelslim.core.train.dataset.shard_merger import ShardMerger
from msmodelslim.utils.exception import InvalidDatasetError


def _dataset(values):
    return Dataset.from_dict({"value": list(values)})


def test_ShardMerger_concatenates_train_shards_in_order_when_eval_absent():
    merged = ShardMerger().merge([_dataset([0, 1]), None, _dataset([]), _dataset([2, 3])])

    assert list(merged.keys()) == ["train"]
    assert merged["train"]["value"] == [0, 1, 2, 3]


def test_ShardMerger_keeps_single_shard_when_only_one_non_empty():
    shard = _dataset([1, 2])

    merged = ShardMerger().merge([shard])

    assert merged["train"] is shard


def test_ShardMerger_raises_when_all_train_shards_empty():
    with pytest.raises(InvalidDatasetError, match="No usable train samples"):
        ShardMerger().merge([None, _dataset([])])


def test_ShardMerger_keeps_eval_split_when_eval_shards_provided():
    merged = ShardMerger().merge([_dataset([1])], [_dataset([2])])

    assert merged["train"]["value"] == [1]
    assert merged["eval"]["value"] == [2]


def test_ShardMerger_raises_when_all_eval_shards_empty():
    with pytest.raises(InvalidDatasetError, match="No usable eval samples"):
        ShardMerger().merge([_dataset([1])], [None, _dataset([])])


def test_ShardMerger_returns_train_only_when_ratio_non_positive():
    merged = ShardMerger().merge([_dataset([1, 2, 3])], ratio=0.0)

    assert list(merged.keys()) == ["train"]
    assert merged["train"]["value"] == [1, 2, 3]


def test_ShardMerger_splits_disjoint_complete_train_when_ratio_positive():
    merged = ShardMerger(seed=7).merge([_dataset([0, 1, 2, 3])], ratio=0.5)

    assert len(merged["train"]) == 2
    assert len(merged["eval"]) == 2
    assert set(merged["train"]["value"]).isdisjoint(merged["eval"]["value"])
    assert set(merged["train"]["value"]) | set(merged["eval"]["value"]) == {0, 1, 2, 3}


def test_ShardMerger_raises_when_ratio_split_needs_two_samples():
    with pytest.raises(InvalidDatasetError, match="Need at least 2 samples"):
        ShardMerger().merge([_dataset([1])], ratio=0.5)


def test_ShardMerger_keeps_at_least_one_train_sample_when_ratio_near_one():
    merged = ShardMerger().merge([_dataset([0, 1, 2])], ratio=0.99)

    assert len(merged["train"]) == 1
    assert len(merged["eval"]) == 2
