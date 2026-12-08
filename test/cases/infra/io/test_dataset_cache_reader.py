#!/usr/bin/env python
# -*- coding: UTF-8 -*-
# pylint: disable=unnecessary-lambda

from unittest.mock import MagicMock

from datasets import Dataset, DatasetDict

from msmodelslim.infra.io import dataset_cache_reader as reader_module
from msmodelslim.infra.io.dataset_cache_reader import DatasetCacheReader


def test_DatasetCacheReader_returns_none_when_cache_directory_missing(tmp_path):
    assert DatasetCacheReader().load(tmp_path / "missing") is None


def test_DatasetCacheReader_returns_none_when_marker_missing(tmp_path):
    cache_path = tmp_path / "cache"
    cache_path.mkdir()

    assert DatasetCacheReader().load(cache_path) is None


def test_DatasetCacheReader_loads_dataset_dict_when_marker_present(tmp_path):
    cache_path = tmp_path / "cache"
    dataset = DatasetDict({"train": Dataset.from_dict({"value": [1, 2]})})
    dataset.save_to_disk(str(cache_path))

    loaded = DatasetCacheReader().load(cache_path)

    assert loaded["train"]["value"] == [1, 2]


def test_DatasetCacheReader_returns_none_when_load_fails(tmp_path, monkeypatch):
    cache_path = tmp_path / "cache"
    cache_path.mkdir()
    (cache_path / "dataset_dict.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr("datasets.load_from_disk", MagicMock(side_effect=RuntimeError("broken cache")))
    monkeypatch.setattr(reader_module, "get_logger", lambda: MagicMock())

    assert DatasetCacheReader().load(cache_path) is None
