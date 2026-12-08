#!/usr/bin/env python
# -*- coding: UTF-8 -*-

from unittest.mock import patch

import pytest

from msmodelslim.core.train.dataset.train_dataset_config import TrainDatasetConfig
from msmodelslim.utils.exception import SchemaValidateError


def _file(tmp_path, name="train.jsonl", content='{"text":"x"}\n'):
    path = tmp_path / name
    path.write_text(content, encoding="utf-8")
    return path


def test_TrainDatasetConfig_defaults_to_assistant_mode_and_optional_eval_when_minimal(tmp_path):
    data = _file(tmp_path)

    cfg = TrainDatasetConfig(train_path=str(data))

    assert cfg.train_path.endswith("train.jsonl")
    assert cfg.eval_path is None
    assert cfg.ratio_eval_samples == 0.0
    assert cfg.label_mode == "assistant"
    assert cfg.model_max_length == 8192


def test_TrainDatasetConfig_trims_paths_when_values_have_whitespace(tmp_path):
    data = _file(tmp_path)
    eval_file = _file(tmp_path, "eval.jsonl")

    cfg = TrainDatasetConfig(train_path=f"  {data}  ", eval_path=f" {eval_file} ")

    assert cfg.train_path == str(data)
    assert cfg.eval_path == str(eval_file)


def test_TrainDatasetConfig_keeps_answer_mode_when_configured(tmp_path):
    cfg = TrainDatasetConfig(train_path=str(_file(tmp_path)), label_mode="answer")

    assert cfg.label_mode == "answer"


def test_TrainDatasetConfig_treats_blank_eval_path_as_none(tmp_path):
    cfg = TrainDatasetConfig(train_path=str(_file(tmp_path)), eval_path="   ")

    assert cfg.eval_path is None


def test_TrainDatasetConfig_raises_when_train_path_unreadable(tmp_path):
    with patch(
        "msmodelslim.core.train.dataset.train_dataset_config.convert_to_readable_file",
        side_effect=SchemaValidateError("unreadable", action="fix"),
    ):
        with pytest.raises(SchemaValidateError, match="unreadable"):
            TrainDatasetConfig(train_path=str(tmp_path / "missing.jsonl"))


@pytest.mark.parametrize("ratio", [1.0, -0.1, 2])
def test_TrainDatasetConfig_rejects_ratio_out_of_range_when_configured(tmp_path, ratio):
    data = _file(tmp_path)

    with pytest.raises(SchemaValidateError, match=r"ratio_eval_samples must be in \[0, 1\)"):
        TrainDatasetConfig(train_path=str(data), ratio_eval_samples=ratio)


def test_TrainDatasetConfig_rejects_bool_ratio_when_configured(tmp_path):
    data = _file(tmp_path)

    with pytest.raises(SchemaValidateError, match=r"ratio_eval_samples must be in \[0, 1\)"):
        TrainDatasetConfig(train_path=str(data), ratio_eval_samples=True)


def test_TrainDatasetConfig_coerces_numeric_string_ratio_when_configured(tmp_path):
    cfg = TrainDatasetConfig(train_path=str(_file(tmp_path)), ratio_eval_samples="0.5")

    assert cfg.ratio_eval_samples == 0.5


def test_TrainDatasetConfig_accepts_zero_ratio_when_configured(tmp_path):
    cfg = TrainDatasetConfig(train_path=str(_file(tmp_path)), ratio_eval_samples=0)

    assert cfg.ratio_eval_samples == 0.0


def test_TrainDatasetConfig_rejects_unknown_label_mode_when_configured(tmp_path):
    data = _file(tmp_path)

    with pytest.raises(SchemaValidateError, match="label_mode"):
        TrainDatasetConfig(train_path=str(data), label_mode="assistant_and_answer")


def test_TrainDatasetConfig_rejects_non_positive_model_max_length_when_configured(tmp_path):
    data = _file(tmp_path)

    with pytest.raises(Exception):
        TrainDatasetConfig(train_path=str(data), model_max_length=0)


def test_TrainDatasetConfig_rejects_extra_fields_when_configured(tmp_path):
    data = _file(tmp_path)

    with pytest.raises(Exception):
        TrainDatasetConfig(train_path=str(data), unexpected=True)
