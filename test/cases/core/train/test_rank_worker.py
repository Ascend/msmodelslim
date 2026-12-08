#!/usr/bin/env python
# -*- coding: UTF-8 -*-

import inspect
from unittest.mock import MagicMock

import pytest

from msmodelslim.core.const import DeviceType
from msmodelslim.core.train.rank_worker import train
from msmodelslim.utils.exception import SchemaValidateError


def _write_yaml(tmp_path, *, include_train=True, include_dataset=True):
    data = tmp_path / "train.jsonl"
    data.write_text('{"text":"a"}\n', encoding="utf-8")
    lines = ["type: generic"]
    if include_dataset:
        lines.extend([f"dataset: {{train_path: '{data}', model_max_length: 16}}"])
    if include_train:
        lines.extend(["train: {max_steps: 1}"])
    path = tmp_path / "task.yaml"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path, data


def test_rank_worker_train_builds_generic_core_trainer_without_parts(tmp_path, monkeypatch):
    config_path, data = _write_yaml(tmp_path)
    trainer_cls = MagicMock()
    monkeypatch.setattr("msmodelslim.core.train.rank_worker.CoreTrainer", trainer_cls)
    model_dir = tmp_path / "model"
    model_dir.mkdir()

    train(
        [
            "--config",
            str(config_path),
            "--model-path",
            str(model_dir),
            "--model-type",
            "Dummy",
            "--save-path",
            str(tmp_path / "out"),
            "--device",
            "cpu",
        ]
    )

    kwargs = trainer_cls.call_args.kwargs
    assert kwargs["model_type"] == "Dummy"
    assert kwargs["model_path"] == model_dir
    assert kwargs["train_cfg"].max_steps == 1
    assert kwargs["dataset_cfg"].train_path == str(data)
    assert kwargs["dataset_cfg"].model_max_length == 16
    assert kwargs["device"] is DeviceType.CPU
    trainer_cls.return_value.train.assert_called_once()


@pytest.mark.parametrize(("include_train", "include_dataset"), [(False, True), (True, False)])
def test_rank_worker_train_requires_generic_sections(tmp_path, monkeypatch, include_train, include_dataset):
    config_path, _ = _write_yaml(tmp_path, include_train=include_train, include_dataset=include_dataset)
    monkeypatch.setattr("msmodelslim.core.train.rank_worker.CoreTrainer", MagicMock())
    model_dir = tmp_path / "model"
    model_dir.mkdir()

    with pytest.raises(SchemaValidateError, match="train and dataset"):
        train(
            [
                "--config",
                str(config_path),
                "--model-path",
                str(model_dir),
                "--model-type",
                "Dummy",
                "--save-path",
                str(tmp_path / "out"),
                "--device",
                "cpu",
            ]
        )


def test_rank_worker_does_not_import_qat_layer():
    import msmodelslim.core.train.rank_worker as module

    source = inspect.getsource(module)
    assert "msmodelslim.app.train.qat" not in source
    assert "qparam_names" not in source
