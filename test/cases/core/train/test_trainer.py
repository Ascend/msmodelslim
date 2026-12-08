#!/usr/bin/env python
# -*- coding: UTF-8 -*-

import inspect
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from torch import nn

from msmodelslim.core.const import DeviceType
from msmodelslim.core.train.config import TrainConfig
from msmodelslim.core.train.dataset.train_dataset_config import TrainDatasetConfig
from msmodelslim.core.train.protocol import ITrainModelLoader
from msmodelslim.core.train.trainer import CoreTrainer
from msmodelslim.core.train.trainer_parts import TrainerParts
from msmodelslim.utils.exception import SchemaValidateError


class _FakeLoader(ITrainModelLoader):
    def __init__(self, calls):
        self.calls = calls

    def load_tokenizer_for_train(self, model_max_length):
        self.calls.append(("tokenizer", model_max_length))
        return SimpleNamespace(model_max_length=model_max_length)

    def load_model_for_train(self):
        self.calls.append(("model",))
        return nn.Linear(2, 2)


def _dataset_cfg(tmp_path):
    data = tmp_path / "train.jsonl"
    data.write_text('{"text":"a"}\n', encoding="utf-8")
    return TrainDatasetConfig(train_path=str(data), model_max_length=16)


def _core_trainer(tmp_path, *, build_parts=None):
    return CoreTrainer(
        model_type="Dummy",
        model_path=tmp_path / "model",
        train_cfg=TrainConfig(max_steps=1),
        dataset_cfg=_dataset_cfg(tmp_path),
        output_dir=tmp_path / "out",
        device=DeviceType.CPU,
        build_parts=build_parts,
    )


def test_CoreTrainer_train_runs_generic_lifecycle_in_order(tmp_path, monkeypatch):
    calls = []
    adapter = _FakeLoader(calls)
    factory = MagicMock()
    factory.return_value.create.return_value = adapter
    monkeypatch.setattr("msmodelslim.core.train.trainer.PluginModelFactory", factory)
    monkeypatch.setattr(
        "msmodelslim.core.train.trainer.initialize_process_group",
        lambda device: {"world_size": 1, "local_rank": 0, "process_index": 0, "device": str(device)},
    )
    builder = MagicMock()
    builder.return_value.build.return_value = (["train"], ["eval"])
    monkeypatch.setattr("msmodelslim.core.train.trainer.TrainDatasetBuilder", builder)
    hf_trainer_cls = MagicMock()
    monkeypatch.setattr("msmodelslim.core.train.trainer._CoreHFTrainer", hf_trainer_cls)

    def build_parts(model):
        calls.append(("parts", model))
        return TrainerParts(
            optimizer_cls=None,
            optimizer_groups=(),
            loss_fn=None,
            checkpoint_save=None,
        )

    trainer = _core_trainer(tmp_path, build_parts=build_parts)
    trainer.train()

    assert calls == [
        ("tokenizer", 16),
        ("model",),
        ("parts", trainer.model),
    ]
    hf_trainer_cls.return_value.train.assert_called_once()
    builder.assert_called_once()
    assert builder.call_args.kwargs["max_length"] == 16
    assert builder.call_args.kwargs["rank"] == 0
    assert builder.call_args.kwargs["world_size"] == 1


def test_CoreTrainer_train_uses_default_empty_parts_when_callback_omitted(tmp_path, monkeypatch):
    calls = []
    factory = MagicMock()
    factory.return_value.create.return_value = _FakeLoader(calls)
    monkeypatch.setattr("msmodelslim.core.train.trainer.PluginModelFactory", factory)
    monkeypatch.setattr(
        "msmodelslim.core.train.trainer.initialize_process_group",
        lambda device: {"world_size": 1, "local_rank": 0, "process_index": 0, "device": str(device)},
    )
    builder = MagicMock()
    builder.return_value.build.return_value = (["train"], None)
    monkeypatch.setattr("msmodelslim.core.train.trainer.TrainDatasetBuilder", builder)
    hf_trainer_cls = MagicMock()
    monkeypatch.setattr("msmodelslim.core.train.trainer._CoreHFTrainer", hf_trainer_cls)

    trainer = _core_trainer(tmp_path)
    trainer.train()

    assert trainer.parts.optimizer_cls is None
    assert trainer.parts.optimizer_groups == ()
    assert trainer.parts.loss_fn is None
    assert trainer.parts.checkpoint_save is None
    # collator 由数据模块提供：任务侧不指定时由 CoreTrainer 注入。
    assert trainer.parts.data_collator is trainer.data_module.data_collator
    hf_trainer_cls.return_value.train.assert_called_once()


def test_CoreTrainer_train_keeps_explicit_data_collator(tmp_path, monkeypatch):
    calls = []
    factory = MagicMock()
    factory.return_value.create.return_value = _FakeLoader(calls)
    monkeypatch.setattr("msmodelslim.core.train.trainer.PluginModelFactory", factory)
    monkeypatch.setattr(
        "msmodelslim.core.train.trainer.initialize_process_group",
        lambda device: {"world_size": 1, "local_rank": 0, "process_index": 0, "device": str(device)},
    )
    builder = MagicMock()
    builder.return_value.build.return_value = (["train"], None)
    monkeypatch.setattr("msmodelslim.core.train.trainer.TrainDatasetBuilder", builder)
    monkeypatch.setattr("msmodelslim.core.train.trainer._CoreHFTrainer", MagicMock())

    def explicit_collator(features):
        return features

    def build_parts(model):
        return TrainerParts(
            optimizer_cls=None,
            optimizer_groups=(),
            loss_fn=None,
            checkpoint_save=None,
            data_collator=explicit_collator,
        )

    trainer = _core_trainer(tmp_path, build_parts=build_parts)
    trainer.train()

    assert trainer.parts.data_collator is explicit_collator


def test_CoreTrainer_train_rejects_adapter_without_loader_interface(tmp_path, monkeypatch):
    factory = MagicMock()
    factory.return_value.create.return_value = object()
    monkeypatch.setattr("msmodelslim.core.train.trainer.PluginModelFactory", factory)

    trainer = _core_trainer(tmp_path)
    with pytest.raises(SchemaValidateError, match="ITrainModelLoader"):
        trainer.train()


def test_CoreTrainer_train_rejects_build_parts_with_wrong_type(tmp_path, monkeypatch):
    calls = []
    factory = MagicMock()
    factory.return_value.create.return_value = _FakeLoader(calls)
    monkeypatch.setattr("msmodelslim.core.train.trainer.PluginModelFactory", factory)
    monkeypatch.setattr(
        "msmodelslim.core.train.trainer.initialize_process_group",
        lambda device: {"world_size": 1, "local_rank": 0, "process_index": 0, "device": str(device)},
    )
    builder = MagicMock()
    builder.return_value.build.return_value = (["train"], None)
    monkeypatch.setattr("msmodelslim.core.train.trainer.TrainDatasetBuilder", builder)

    trainer = _core_trainer(tmp_path, build_parts=lambda model: {"bad": True})
    with pytest.raises(SchemaValidateError, match="TrainerParts"):
        trainer.train()


def test_CoreTrainer_build_training_args_forces_generic_policy(tmp_path):
    trainer = _core_trainer(tmp_path)
    args = trainer._build_training_args(has_eval_dataset=True)
    assert args.bf16 is True
    assert str(args.save_strategy) == "SaveStrategy.STEPS"
    assert args.eval_strategy == "steps"
    assert args.metric_for_best_model == "eval_loss"
    assert args.greater_is_better is False
    assert args.prediction_loss_only is True


def test_CoreTrainer_build_training_args_disables_eval_when_dataset_missing(tmp_path):
    trainer = _core_trainer(tmp_path)
    args = trainer._build_training_args(has_eval_dataset=False)
    assert args.eval_strategy == "no"
    assert args.load_best_model_at_end is False


def test_core_trainer_does_not_import_qat_task_layer():
    import msmodelslim.core.train.trainer as module

    source = inspect.getsource(module)
    assert "msmodelslim.app.train.qat" not in source
    assert "qparam_names" not in source
    assert "CheckpointSaverFormat" not in source
