#!/usr/bin/env python
# -*- coding: UTF-8 -*-

import json

import pytest

from msmodelslim.infra.dataset_loader.train_jsonl_dataset_loader import TrainJsonlDatasetLoader
from msmodelslim.utils.exception import InvalidDatasetError


def _write(path, text):
    path.write_text(text, encoding="utf-8")
    return str(path)


def test_TrainJsonlDatasetLoader_shards_file_without_duplicates(tmp_path):
    data = tmp_path / "train.jsonl"
    _write(data, "".join(json.dumps({"text": f"row-{index}"}) + "\n" for index in range(10)))
    loader = TrainJsonlDatasetLoader()

    shards = [loader.load(str(data), rank=rank, world_size=4) for rank in range(4)]
    values = [row["text"] for shard in shards for row in shard]

    assert len(values) == 10
    assert len(set(values)) == 10
    assert sorted(values) == [f"row-{index}" for index in range(10)]
    assert [len(shard) for shard in shards] == [3, 2, 3, 2]


def test_TrainJsonlDatasetLoader_shards_variable_line_lengths_exactly_once(tmp_path):
    data = tmp_path / "train.jsonl"
    values = [f"row-{index}-" + ("x" * (index % 7)) for index in range(23)]
    _write(data, "".join(json.dumps({"text": value}) + "\n" for value in values))
    loader = TrainJsonlDatasetLoader()

    shards = [loader.load(str(data), rank=rank, world_size=5) for rank in range(5)]
    loaded = [row["text"] for shard in shards for row in shard]

    assert sorted(loaded) == sorted(values)
    assert len(loaded) == len(set(loaded)) == len(values)


def test_TrainJsonlDatasetLoader_reads_json_array_by_shard(tmp_path):
    data = tmp_path / "train.json"
    _write(data, json.dumps([{"text": f"row-{index}"} for index in range(6)]))
    loader = TrainJsonlDatasetLoader()

    first = loader.load(str(data), rank=0, world_size=2)
    second = loader.load(str(data), rank=1, world_size=2)

    assert [row["text"] for row in first] == ["row-0", "row-1", "row-2"]
    assert [row["text"] for row in second] == ["row-3", "row-4", "row-5"]


def test_TrainJsonlDatasetLoader_reads_json_object_line_when_file_is_not_array(tmp_path):
    data = tmp_path / "train.json"
    _write(data, '{"text":"single"}\n')

    rows = TrainJsonlDatasetLoader().load(str(data))

    assert rows == [{"text": "single"}]


def test_TrainJsonlDatasetLoader_wraps_bare_string_rows(tmp_path):
    data = tmp_path / "train.jsonl"
    _write(data, '"hello"\n"world"\n')

    rows = TrainJsonlDatasetLoader().load(str(data))

    assert rows == [{"text": "hello"}, {"text": "world"}]


def test_TrainJsonlDatasetLoader_handles_utf8_bom_and_blank_lines(tmp_path):
    data = tmp_path / "train.jsonl"
    data.write_bytes(b"\xef\xbb\xbf{\"text\":\"a\"}\n\n  \n{\"text\":\"b\"}\n")

    rows = TrainJsonlDatasetLoader().load(str(data))

    assert rows == [{"text": "a"}, {"text": "b"}]


def test_TrainJsonlDatasetLoader_uses_jsonl_for_unknown_suffix(tmp_path):
    data = tmp_path / "train.txt"
    _write(data, '{"text":"a"}\n')

    assert TrainJsonlDatasetLoader().load(str(data)) == [{"text": "a"}]


def test_TrainJsonlDatasetLoader_raises_when_file_missing(tmp_path):
    with pytest.raises(InvalidDatasetError, match="not a readable file"):
        TrainJsonlDatasetLoader().load(str(tmp_path / "missing.jsonl"))


@pytest.mark.parametrize(
    ("rank", "world_size", "message"),
    [(0, 0, "world_size must be at least 1"), (2, 2, "rank must be in"), (-1, 2, "rank must be in")],
)
def test_TrainJsonlDatasetLoader_rejects_invalid_shard_when_called(tmp_path, rank, world_size, message):
    data = tmp_path / "train.jsonl"
    _write(data, '{"text":"a"}\n')

    with pytest.raises(InvalidDatasetError, match=message):
        TrainJsonlDatasetLoader().load(str(data), rank=rank, world_size=world_size)


def test_TrainJsonlDatasetLoader_raises_when_single_process_file_is_empty(tmp_path):
    data = tmp_path / "train.jsonl"
    _write(data, "")

    with pytest.raises(InvalidDatasetError, match="No samples loaded"):
        TrainJsonlDatasetLoader().load(str(data))


def test_TrainJsonlDatasetLoader_returns_empty_shard_when_multi_process_file_is_empty(tmp_path):
    data = tmp_path / "train.jsonl"
    _write(data, "")

    assert TrainJsonlDatasetLoader().load(str(data), rank=0, world_size=2) == []


def test_TrainJsonlDatasetLoader_raises_when_line_is_invalid_json(tmp_path):
    data = tmp_path / "train.jsonl"
    _write(data, "not-json\nnot-json\n")

    with pytest.raises(InvalidDatasetError, match="Invalid JSON line"):
        TrainJsonlDatasetLoader().load(str(data), rank=0, world_size=2)


def test_TrainJsonlDatasetLoader_raises_when_json_array_is_malformed(tmp_path):
    data = tmp_path / "train.json"
    _write(data, "[{bad json}]")

    with pytest.raises(InvalidDatasetError, match="Invalid JSON array"):
        TrainJsonlDatasetLoader().load(str(data))


def test_TrainJsonlDatasetLoader_raises_when_sample_is_not_object_or_string(tmp_path):
    data = tmp_path / "train.json"
    _write(data, json.dumps([1, 2]))

    with pytest.raises(InvalidDatasetError, match="Unsupported sample type"):
        TrainJsonlDatasetLoader().load(str(data))
