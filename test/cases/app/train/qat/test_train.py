#!/usr/bin/env python
# -*- coding: UTF-8 -*-

from types import SimpleNamespace
from unittest.mock import MagicMock

from msmodelslim.app.train.qat.train import train
from msmodelslim.core.const import DeviceType


def test_qat_train_builds_core_trainer_and_parts_callback(tmp_path, monkeypatch):
    config = SimpleNamespace(train=object(), dataset=object())
    load_mock = MagicMock(return_value=config)
    parts_mock = MagicMock(return_value="parts")
    trainer_cls = MagicMock()
    monkeypatch.setattr("msmodelslim.app.train.qat.train.load_train_task_config", load_mock)
    monkeypatch.setattr("msmodelslim.app.train.qat.train.build_qat_trainer_parts", parts_mock)
    monkeypatch.setattr("msmodelslim.app.train.qat.train.CoreTrainer", trainer_cls)
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    config_path = tmp_path / "qat.yaml"
    config_path.write_text("type: qat\n", encoding="utf-8")

    train(
        [
            "--config",
            str(config_path),
            "--model-path",
            str(model_dir),
            "--model-type",
            "Qwen3",
            "--save-path",
            str(tmp_path / "out"),
            "--device",
            "cpu",
        ]
    )

    kwargs = trainer_cls.call_args.kwargs
    assert kwargs["model_type"] == "Qwen3"
    assert kwargs["model_path"] == model_dir
    assert kwargs["train_cfg"] is config.train
    assert kwargs["dataset_cfg"] is config.dataset
    assert kwargs["device"] is DeviceType.CPU
    kwargs["build_parts"]("model")
    parts_mock.assert_called_once_with(
        config,
        model="model",
        source_model_path=str(model_dir),
    )
    trainer_cls.return_value.train.assert_called_once()
