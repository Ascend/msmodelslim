#!/usr/bin/env python
# -*- coding: UTF-8 -*-

from types import SimpleNamespace

from msmodelslim.core.train.dataset.dataset_cache_key import DatasetCacheKey
from msmodelslim.core.train.dataset.train_dataset_config import TrainDatasetConfig


class _Tokenizer:
    vocab_size = 128
    model_max_length = 512
    bos_token_id = 1
    eos_token_id = 2
    pad_token_id = 0
    unk_token_id = 3
    name_or_path = "tokenizer-a"


def _file(tmp_path, name="train.jsonl", content='{"text":"x"}\n'):
    path = tmp_path / name
    path.write_text(content, encoding="utf-8")
    return path


def _config(tmp_path, **kwargs):
    defaults = dict(train_path=str(_file(tmp_path)))
    defaults.update(kwargs)
    return TrainDatasetConfig(**defaults)


def test_DatasetCacheKey_build_is_deterministic_when_inputs_unchanged(tmp_path):
    config = _config(tmp_path)

    first = DatasetCacheKey.build(config, _Tokenizer(), 256, cache_root=tmp_path / "cache")
    second = DatasetCacheKey.build(config, _Tokenizer(), 256, cache_root=tmp_path / "cache")

    assert first == second
    assert first.name.startswith("qat__Tokenizer_")
    assert first.parent == tmp_path / "cache"


def test_DatasetCacheKey_build_uses_default_cache_root_when_absent(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = _config(tmp_path)

    path = DatasetCacheKey.build(config, _Tokenizer(), 256)

    assert path.parent == tmp_path / ".dataset_cache" / "tokenized"


def test_DatasetCacheKey_build_changes_with_label_mode_when_config_differs(tmp_path):
    first = DatasetCacheKey.build(_config(tmp_path), _Tokenizer(), 256, cache_root=tmp_path / "c")
    second = DatasetCacheKey.build(_config(tmp_path, label_mode="answer"), _Tokenizer(), 256, cache_root=tmp_path / "c")

    assert first != second


def test_DatasetCacheKey_build_changes_with_max_length_and_ratio(tmp_path):
    config = _config(tmp_path)
    base = DatasetCacheKey.build(config, _Tokenizer(), 256, cache_root=tmp_path / "c")
    longer = DatasetCacheKey.build(config, _Tokenizer(), 512, cache_root=tmp_path / "c")
    ratio = DatasetCacheKey.build(
        _config(tmp_path, ratio_eval_samples=0.2), _Tokenizer(), 256, cache_root=tmp_path / "c"
    )

    assert len({base, longer, ratio}) == 3


def test_DatasetCacheKey_build_changes_with_eval_file_when_present(tmp_path):
    train = _file(tmp_path)
    eval_file = _file(tmp_path, "eval.jsonl")
    base = DatasetCacheKey.build(
        TrainDatasetConfig(train_path=str(train)), _Tokenizer(), 256, cache_root=tmp_path / "c"
    )
    with_eval = DatasetCacheKey.build(
        TrainDatasetConfig(train_path=str(train), eval_path=str(eval_file)),
        _Tokenizer(),
        256,
        cache_root=tmp_path / "c",
    )

    assert base != with_eval


def test_DatasetCacheKey_build_changes_when_train_file_content_changes(tmp_path):
    config = _config(tmp_path)
    first = DatasetCacheKey.build(config, _Tokenizer(), 256, cache_root=tmp_path / "c")
    _file(tmp_path, content='{"text":"longer content"}\n')
    second = DatasetCacheKey.build(config, _Tokenizer(), 256, cache_root=tmp_path / "c")

    assert first != second


def test_DatasetCacheKey_build_changes_when_tokenizer_attributes_or_chat_template_change(tmp_path):
    config = _config(tmp_path)
    class_a = type("TokenizerA", (_Tokenizer,), {"chat_template": "{{ messages }}"})()
    class_b = type("TokenizerA", (_Tokenizer,), {"chat_template": "{{ other }}"})()
    class_c = type("TokenizerA", (_Tokenizer,), {"vocab_size": 129})()

    paths = {
        DatasetCacheKey.build(config, tokenizer, 256, cache_root=tmp_path / "c")
        for tokenizer in (class_a, class_b, class_c)
    }

    assert len(paths) == 3


def test_DatasetCacheKey_build_supports_tokenizer_without_optional_attributes(tmp_path):
    tokenizer = SimpleNamespace()

    path = DatasetCacheKey.build(_config(tmp_path), tokenizer, 16, cache_root=tmp_path / "c")

    assert path.name.startswith("qat_SimpleNamespace_")
