#!/usr/bin/env python
# -*- coding: UTF-8 -*-
# pylint: disable=unnecessary-lambda,use-implicit-booleaness-not-comparison

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from torch import nn

from msmodelslim.core.train import hf_trainer as hf_module
from msmodelslim.core.train.hf_trainer import (
    _CoreHFTrainer,
    _assign_unique_meta_data_ptrs,
    _checkpoint_eval_loss,
    _fsdp2_unique_meta_ptrs_enabled,
    _retain_best_eval_checkpoints,
)
from msmodelslim.core.train.trainer_parts import TrainerParts
from msmodelslim.utils.exception import SchemaValidateError


def _trainer(**attrs):
    trainer = object.__new__(_CoreHFTrainer)
    for name, value in attrs.items():
        setattr(trainer, name, value)
    return trainer


def test_assign_unique_meta_data_ptrs_gives_each_meta_param_unique_positive_pointer_when_called():
    model = nn.Linear(2, 2, device="meta")

    assigned = _assign_unique_meta_data_ptrs(model)

    pointers = [param.data_ptr() for param in model.parameters()]
    assert assigned == 2
    assert len(set(pointers)) == 2
    assert all(pointer > 0 for pointer in pointers)


def test_assign_unique_meta_data_ptrs_is_idempotent_when_called_twice():
    model = nn.Linear(2, 2, device="meta")
    _assign_unique_meta_data_ptrs(model)
    first = [param.data_ptr() for param in model.parameters()]

    assigned = _assign_unique_meta_data_ptrs(model)

    assert assigned == 0
    assert [param.data_ptr() for param in model.parameters()] == first


def test_assign_unique_meta_data_ptrs_leaves_materialized_model_untouched_when_called():
    model = nn.Linear(2, 2)

    assert _assign_unique_meta_data_ptrs(model) == 0
    assert all("data_ptr" not in getattr(param, "__dict__", {}) for param in model.parameters())


@pytest.mark.parametrize(
    ("value", "enabled"), [(None, True), ("1", True), ("true", True), ("0", False), ("off", False), ("No", False)]
)
def test_fsdp2_unique_meta_ptrs_enabled_reads_env_when_set(monkeypatch, value, enabled):
    if value is None:
        monkeypatch.delenv("QAT_FSDP2_UNIQUE_META_PTRS", raising=False)
    else:
        monkeypatch.setenv("QAT_FSDP2_UNIQUE_META_PTRS", value)

    assert _fsdp2_unique_meta_ptrs_enabled() is enabled


def test_checkpoint_eval_loss_returns_none_when_state_missing(tmp_path):
    assert _checkpoint_eval_loss(tmp_path / "checkpoint-1") is None


def test_checkpoint_eval_loss_returns_none_when_state_invalid_json(tmp_path, monkeypatch):
    checkpoint = tmp_path / "checkpoint-1"
    checkpoint.mkdir()
    (checkpoint / "trainer_state.json").write_text("not-json", encoding="utf-8")
    monkeypatch.setattr(hf_module, "get_logger", lambda: MagicMock())

    assert _checkpoint_eval_loss(checkpoint) is None


def test_checkpoint_eval_loss_returns_none_when_state_not_mapping(tmp_path):
    checkpoint = tmp_path / "checkpoint-1"
    checkpoint.mkdir()
    (checkpoint / "trainer_state.json").write_text("[]", encoding="utf-8")

    assert _checkpoint_eval_loss(checkpoint) is None


def test_checkpoint_eval_loss_returns_latest_valid_eval_loss_when_history_has_multiple(tmp_path):
    checkpoint = tmp_path / "checkpoint-1"
    checkpoint.mkdir()
    (checkpoint / "trainer_state.json").write_text(
        json.dumps(
            {
                "log_history": [
                    {"eval_loss": 2.0},
                    "not-a-dict",
                    {"eval_loss": "bad"},
                    {"loss": 1.0},
                    {"eval_loss": 0.25},
                ]
            }
        ),
        encoding="utf-8",
    )

    assert _checkpoint_eval_loss(checkpoint) == 0.25


def test_retain_best_eval_checkpoints_returns_empty_when_limit_disabled_or_root_missing(tmp_path):
    assert _retain_best_eval_checkpoints(str(tmp_path), None) == []
    assert _retain_best_eval_checkpoints(str(tmp_path), 0) == []
    assert _retain_best_eval_checkpoints(str(tmp_path / "missing"), 2) == []


def test_retain_best_eval_checkpoints_keeps_all_when_count_within_limit(tmp_path):
    for step in (1, 2):
        (tmp_path / f"checkpoint-{step}").mkdir()

    assert _retain_best_eval_checkpoints(str(tmp_path), 2) == []
    assert sorted(path.name for path in tmp_path.iterdir()) == ["checkpoint-1", "checkpoint-2"]


def test_retain_best_eval_checkpoints_keeps_latest_and_lowest_loss_when_over_limit(tmp_path):
    losses = {1: 0.9, 2: 0.1, 3: 0.5, 4: 0.8}
    for step, loss in losses.items():
        checkpoint = tmp_path / f"checkpoint-{step}"
        checkpoint.mkdir()
        (checkpoint / "trainer_state.json").write_text(
            json.dumps({"log_history": [{"eval_loss": loss}]}), encoding="utf-8"
        )
    (tmp_path / "not-a-checkpoint").mkdir()

    deleted = _retain_best_eval_checkpoints(str(tmp_path), 2)

    assert [path.name for path in deleted] == ["checkpoint-1", "checkpoint-3"]
    assert sorted(path.name for path in tmp_path.iterdir() if path.name.startswith("checkpoint-")) == [
        "checkpoint-2",
        "checkpoint-4",
    ]


def test_retain_best_eval_checkpoints_keeps_latest_only_when_states_lack_eval_loss(tmp_path):
    for step in (1, 2, 3):
        checkpoint = tmp_path / f"checkpoint-{step}"
        checkpoint.mkdir()
        (checkpoint / "trainer_state.json").write_text(json.dumps({"log_history": []}), encoding="utf-8")

    deleted = _retain_best_eval_checkpoints(str(tmp_path), 1)

    assert [path.name for path in deleted] == ["checkpoint-1", "checkpoint-2"]
    assert [path.name for path in tmp_path.iterdir()] == ["checkpoint-3"]


@pytest.mark.parametrize(("version", "expected"), [(2, True), (1, False), (None, False)])
def test_CoreHFTrainer_is_fsdp2_enabled_detects_plugin_version_when_called(version, expected):
    plugin = SimpleNamespace(fsdp_version=version)
    trainer = _trainer(accelerator=SimpleNamespace(state=SimpleNamespace(fsdp_plugin=plugin)))

    assert trainer._is_fsdp2_enabled() is expected


def test_CoreHFTrainer_validate_optimizer_param_groups_accepts_unique_params_when_called():
    param_a = nn.Parameter(torch.ones(1))
    optimizer = SimpleNamespace(param_groups=[{"params": [param_a], "qat_group": "weight", "lr": 0.1}])

    _CoreHFTrainer._validate_optimizer_param_groups_unique(optimizer)


def test_CoreHFTrainer_validate_optimizer_param_groups_raises_on_duplicate_params_when_called(monkeypatch):
    param = nn.Parameter(torch.ones(1))
    optimizer = SimpleNamespace(param_groups=[{"params": [param, param], "qat_group": "qparam", "lr": 0.1}])
    monkeypatch.setattr(hf_module, "get_logger", lambda: MagicMock())

    with pytest.raises(SchemaValidateError, match="duplicate parameter objects"):
        _CoreHFTrainer._validate_optimizer_param_groups_unique(optimizer)


def test_CoreHFTrainer_create_optimizer_returns_existing_when_already_created():
    existing = object()
    trainer = _trainer(optimizer=existing)

    assert trainer.create_optimizer() is existing


def test_CoreHFTrainer_create_optimizer_delegates_to_super_when_groups_empty(monkeypatch):
    trainer = _trainer(optimizer=None, parts=TrainerParts(None, (), None, None), model_wrapped=None, model="model")
    monkeypatch.setattr(hf_module.Trainer, "create_optimizer", lambda self, model=None: ("super", model))

    assert trainer.create_optimizer("explicit-model") == ("super", "explicit-model")


def test_CoreHFTrainer_create_optimizer_builds_injected_groups_when_configured(monkeypatch):
    class _Optimizer:
        def __init__(self, params, **kwargs):
            self.params = params
            self.kwargs = kwargs

    group = {"params": [nn.Parameter(torch.ones(1))], "qat_group": "weight"}
    trainer = _trainer(
        optimizer=None,
        parts=TrainerParts(_Optimizer, (group,), None, None),
        model_wrapped="wrapped",
        model="model",
        args=SimpleNamespace(learning_rate=0.01),
        accelerator=SimpleNamespace(state=SimpleNamespace(fsdp_plugin=None)),
    )
    monkeypatch.setattr(
        hf_module.Trainer, "get_optimizer_cls_and_kwargs", lambda args, model: (_Optimizer, {"lr": 0.2})
    )
    monkeypatch.setattr(hf_module, "get_logger", lambda: MagicMock())

    optimizer = trainer.create_optimizer()

    assert isinstance(optimizer, _Optimizer)
    assert optimizer.params == [group]
    assert optimizer.kwargs == {"lr": 0.2}


def test_CoreHFTrainer_unwrap_training_model_returns_model_when_no_accelerator():
    model = object()
    assert _trainer(accelerator=None)._unwrap_training_model(model) is model


def test_CoreHFTrainer_unwrap_training_model_falls_back_when_keep_torch_compile_unsupported():
    accelerator = MagicMock()
    accelerator.unwrap_model.side_effect = [TypeError("unsupported"), "unwrapped"]
    trainer = _trainer(accelerator=accelerator)

    assert trainer._unwrap_training_model("model") == "unwrapped"
    assert accelerator.unwrap_model.call_count == 2


def test_CoreHFTrainer_call_injected_loss_returns_none_when_no_loss_fn():
    assert _trainer(parts=TrainerParts(None, (), None, None))._call_injected_loss("m", {}, None) is None


def test_CoreHFTrainer_call_injected_loss_passes_only_supported_kwargs_when_narrow_signature():
    seen = {}

    def loss_fn(model, inputs):
        seen["args"] = (model, inputs)
        return "loss"

    trainer = _trainer(parts=TrainerParts(None, (), loss_fn, None))

    assert trainer._call_injected_loss("m", {"a": 1}, 7) == "loss"
    assert seen["args"] == ("m", {"a": 1})


def test_CoreHFTrainer_call_injected_loss_passes_wrap_and_count_when_kwargs_accepted():
    seen = {}

    def loss_fn(model, inputs, **kwargs):
        seen.update(kwargs)
        return "loss"

    trainer = _trainer(parts=TrainerParts(None, (), loss_fn, None))
    trainer._unwrap_training_model = lambda model: ("unwrapped", model)

    assert trainer._call_injected_loss("m", {}, 7) == "loss"
    assert seen["num_items_in_batch"] == 7
    assert seen["unwrap"]("m") == ("unwrapped", "m")


def test_CoreHFTrainer_compute_loss_returns_scaled_injected_loss_when_averaging_tokens(monkeypatch):
    loss = torch.tensor(2.0)
    trainer = _trainer(
        parts=TrainerParts(None, (), lambda *a, **k: loss, None),
        args=SimpleNamespace(average_tokens_across_devices=True, n_gpu=0),
        accelerator=SimpleNamespace(num_processes=4),
    )
    trainer._call_injected_loss = MagicMock(return_value=loss)

    result = trainer.compute_loss("model", {"labels": torch.ones(1)}, num_items_in_batch=10)

    assert result.item() == 8.0


def test_CoreHFTrainer_compute_loss_returns_outputs_when_injected_loss_returns_tuple():
    loss = torch.tensor(1.0)
    outputs = object()
    trainer = _trainer(
        parts=TrainerParts(None, (), lambda *a, **k: (loss, outputs), None),
        args=SimpleNamespace(average_tokens_across_devices=False, n_gpu=0),
        accelerator=SimpleNamespace(num_processes=1),
    )
    trainer._call_injected_loss = MagicMock(return_value=(loss, outputs))

    result = trainer.compute_loss("model", {"labels": torch.ones(1)}, return_outputs=True)

    assert result == (loss, outputs)


def test_CoreHFTrainer_compute_loss_delegates_to_super_when_no_labels():
    trainer = _trainer(parts=TrainerParts(None, (), None, None))
    trainer._call_super_compute_loss = MagicMock(return_value="super-loss")

    result = trainer.compute_loss("model", {"input_ids": torch.ones(1)})

    assert result == "super-loss"
    trainer._call_super_compute_loss.assert_called_once()


def test_CoreHFTrainer_prediction_step_returns_mean_loss_without_logits():
    trainer = _trainer()
    trainer._prepare_inputs = lambda inputs: inputs
    trainer.compute_loss_context_manager = None
    trainer.compute_loss = MagicMock(return_value=torch.tensor([1.0, 3.0]))

    loss, logits, labels = trainer.prediction_step("model", {"a": 1}, prediction_loss_only=True)

    assert loss.item() == 2.0
    assert logits is None
    assert labels is None


def test_CoreHFTrainer_log_merges_metrics_callback_output_when_configured(monkeypatch):
    trainer = _trainer(parts=TrainerParts(None, (), None, None, log_metrics=lambda trainer, logs: {"extra": 2.0}))
    captured = {}
    monkeypatch.setattr(
        hf_module.Trainer, "log", lambda self, logs, **kwargs: captured.update(logs=logs, kwargs=kwargs)
    )

    trainer.log({"loss": 1.0})

    assert captured["logs"] == {"loss": 1.0, "extra": 2.0}


def test_CoreHFTrainer_save_model_delegates_to_super_when_no_checkpoint_callback(monkeypatch):
    trainer = _trainer(parts=TrainerParts(None, (), None, None))
    captured = {}
    monkeypatch.setattr(
        hf_module.Trainer,
        "save_model",
        lambda self, output_dir=None, _internal_call=False: captured.update(output_dir=output_dir),
    )

    trainer.save_model("out", _internal_call=True)

    assert captured["output_dir"] == "out"


def test_CoreHFTrainer_save_model_calls_injected_checkpoint_and_hub_when_configured():
    save = MagicMock()
    trainer = _trainer(
        parts=TrainerParts(None, (), None, save),
        model="model",
        accelerator="accelerator",
        args=SimpleNamespace(output_dir="default-out", push_to_hub=True, hub_revision="rev"),
        is_fsdp_enabled=True,
    )
    trainer.push_to_hub = MagicMock()

    trainer.save_model(None, _internal_call=False)

    save.assert_called_once_with(
        model="model",
        accelerator="accelerator",
        args=trainer.args,
        output_dir="default-out",
        is_fsdp_enabled=True,
    )
    trainer.push_to_hub.assert_called_once_with(commit_message="Model save", revision="rev")


def test_CoreHFTrainer_evaluate_raises_when_eval_dataset_is_dict():
    trainer = _trainer(parts=TrainerParts(None, (), None, None, eval_fn=lambda *a, **k: {}))

    with pytest.raises(SchemaValidateError, match="dict of eval datasets"):
        trainer.evaluate(eval_dataset={"a": []})


def test_CoreHFTrainer_evaluate_raises_when_no_eval_dataset_configured():
    trainer = _trainer(parts=TrainerParts(None, (), None, None, eval_fn=lambda *a, **k: {}), eval_dataset=None)

    with pytest.raises(SchemaValidateError, match="no eval dataset"):
        trainer.evaluate()


def test_CoreHFTrainer_evaluate_returns_prefixed_metrics_when_eval_fn_returns_mapping():
    trainer = _trainer(
        parts=TrainerParts(
            None,
            (),
            None,
            None,
            eval_fn=lambda trainer, dataset, metric_key_prefix: {
                "loss": 0.5,
                "accuracy": 90,
                "samples": 100,
                "bad": "x",
            },
        ),
        eval_dataset=["eval"],
        _memory_tracker=MagicMock(),
        state=SimpleNamespace(epoch=2.0),
        args=SimpleNamespace(),
        control="control",
        callback_handler=MagicMock(),
    )
    trainer.callback_handler.on_evaluate.return_value = "new-control"
    trainer.log = MagicMock()

    metrics = trainer.evaluate(metric_key_prefix="test")

    assert metrics["test_loss"] == 0.5
    assert metrics["test_accuracy"] == 90.0
    assert "test_bad" not in metrics
    assert metrics["test_samples"] == 100.0
    assert metrics["test_runtime"] >= 0.0
    assert metrics["test_samples_per_second"] > 0.0
    assert metrics["epoch"] == 2.0
    assert trainer.control == "new-control"
    trainer._memory_tracker.start.assert_called_once_with()
    trainer._memory_tracker.stop_and_update_metrics.assert_called_once_with(metrics)


def test_CoreHFTrainer_evaluate_raises_when_eval_fn_omits_loss():
    trainer = _trainer(
        parts=TrainerParts(None, (), None, None, eval_fn=lambda *a, **k: {"accuracy": 90}),
        eval_dataset=["eval"],
        _memory_tracker=MagicMock(),
        state=SimpleNamespace(epoch=1.0),
        args=SimpleNamespace(),
        control="control",
        callback_handler=MagicMock(),
    )

    with pytest.raises(SchemaValidateError, match="must return a 'loss' metric"):
        trainer.evaluate()


def test_CoreHFTrainer_evaluate_raises_when_eval_fn_returns_non_mapping():
    trainer = _trainer(
        parts=TrainerParts(None, (), None, None, eval_fn=lambda *a, **k: [1, 2]),
        eval_dataset=["eval"],
        _memory_tracker=MagicMock(),
        state=SimpleNamespace(epoch=1.0),
        args=SimpleNamespace(),
        control="control",
        callback_handler=MagicMock(),
    )

    with pytest.raises(SchemaValidateError, match="must return a mapping"):
        trainer.evaluate()


def test_CoreHFTrainer_save_checkpoint_restores_limit_and_retains_best_when_should_save(monkeypatch, tmp_path):
    observed = []
    args = SimpleNamespace(save_total_limit=3, should_save=True)
    trainer = _trainer(args=args, _checkpoint_keep_limit=5)
    trainer._get_output_dir = lambda trial=None: str(tmp_path)
    monkeypatch.setattr(
        hf_module.Trainer, "_save_checkpoint", lambda self, model, trial: observed.append(args.save_total_limit)
    )
    retain = MagicMock()
    monkeypatch.setattr(hf_module, "_retain_best_eval_checkpoints", retain)

    trainer._save_checkpoint("model", "trial")

    assert observed == [None]
    assert args.save_total_limit == 3
    retain.assert_called_once_with(str(tmp_path), 5)
