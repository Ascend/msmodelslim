#!/usr/bin/env python
# -*- coding: UTF-8 -*-
# pylint: disable=use-implicit-booleaness-not-comparison

from datasets import Dataset, DatasetDict

from msmodelslim.infra.io.dataset_cache_writer import DatasetCacheWriter


def _row(value):
    return {"input_ids": [value], "attention_mask": [1], "labels": [value]}


def test_DatasetCacheWriter_save_shard_and_load_shards_roundtrip_when_rank_present(tmp_path):
    writer = DatasetCacheWriter()
    cache_path = tmp_path / "cache"

    writer.save_shard(cache_path, rank=0, rows=[_row(1)], split_name="train")

    shards = writer.load_shards(cache_path, split_name="train")
    assert len(shards) == 1
    assert shards[0]["input_ids"] == [[1]]


def test_DatasetCacheWriter_persists_empty_rank_shard(tmp_path):
    writer = DatasetCacheWriter()
    cache_path = tmp_path / "cache"

    writer.save_shard(cache_path, rank=3, rows=[], split_name="train")
    shards = writer.load_shards(cache_path, split_name="train")

    assert len(shards) == 1
    assert len(shards[0]) == 0


def test_DatasetCacheWriter_loads_shards_in_numeric_rank_order(tmp_path):
    writer = DatasetCacheWriter()
    cache_path = tmp_path / "cache"

    writer.save_shard(cache_path, rank=10, rows=[_row(10)], split_name="train")
    writer.save_shard(cache_path, rank=2, rows=[_row(2)], split_name="train")

    shards = writer.load_shards(cache_path, split_name="train")

    assert [shard["input_ids"][0][0] for shard in shards] == [2, 10]


def test_DatasetCacheWriter_returns_empty_list_when_temp_missing(tmp_path):
    assert DatasetCacheWriter().load_shards(tmp_path / "cache", split_name="train") == []


def test_DatasetCacheWriter_save_replaces_existing_cache_and_cleans_temp(tmp_path):
    writer = DatasetCacheWriter()
    cache_path = tmp_path / "cache"
    cache_path.mkdir()
    (cache_path / "old.txt").write_text("old", encoding="utf-8")
    writer.save_shard(cache_path, rank=0, rows=[_row(1)], split_name="train")
    dataset = DatasetDict({"train": Dataset.from_dict({"input_ids": [[5]], "attention_mask": [[1]], "labels": [[5]]})})

    writer.save(cache_path, dataset)

    assert not (cache_path / "old.txt").exists()
    assert not (cache_path / "temp").exists()
    assert (cache_path / "dataset_dict.json").is_file()


def test_DatasetCacheWriter_cleanup_temp_removes_shards_when_present(tmp_path):
    writer = DatasetCacheWriter()
    cache_path = tmp_path / "cache"
    writer.save_shard(cache_path, rank=0, rows=[_row(1)], split_name="train")
    assert (cache_path / "temp").is_dir()

    writer.cleanup_temp(cache_path)

    assert not (cache_path / "temp").exists()


def test_DatasetCacheWriter_cleanup_temp_ignores_missing_path(tmp_path):
    DatasetCacheWriter.cleanup_temp(tmp_path / "missing")

    assert not (tmp_path / "missing").exists()
