#!/usr/bin/env python
# -*- coding: UTF-8 -*-
# pylint: disable=unnecessary-lambda

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from msmodelslim.app.train.qat import checkpoint as checkpoint_module
from msmodelslim.app.train.qat.checkpoint import QATCheckpointSaver


def _saver(**kwargs):
    defaults = dict(
        qparam_names=["weight_clip_val"],
        algorithm_cfg=[{"type": "paretoq"}],
        source_model_path="/source/model",
    )
    defaults.update(kwargs)
    return QATCheckpointSaver(**defaults)


def test_QATCheckpointSaver_copies_constructor_inputs_when_created():
    qparam_names = ["weight_clip_val"]
    algorithm_cfg = [{"type": "paretoq"}]

    saver = QATCheckpointSaver(
        qparam_names=qparam_names,
        algorithm_cfg=algorithm_cfg,
        source_model_path="/src",
    )
    qparam_names.append("extra")
    algorithm_cfg[0]["type"] = "mutated"

    assert saver.qparam_names == ["weight_clip_val"]
    assert saver.algorithm_cfg == [{"type": "paretoq"}]
    assert saver.source_model_path == "/src"


def test_QATCheckpointSaver_uses_empty_defaults_when_algorithm_absent():
    saver = QATCheckpointSaver(qparam_names=[])

    assert saver.algorithm_cfg == []
    assert saver.source_model_path is None


def test_QATCheckpointSaver_writes_checkpoint_when_should_save(tmp_path, monkeypatch):
    log_device_memory = MagicMock()
    empty_cache = MagicMock()
    monkeypatch.setattr(checkpoint_module, "log_device_memory", log_device_memory)
    monkeypatch.setattr(checkpoint_module, "empty_device_cache", empty_cache)
    format_instance = MagicMock()
    format_cls = MagicMock(return_value=format_instance)
    monkeypatch.setattr(checkpoint_module, "CheckpointSaverFormat", format_cls)
    saver = _saver()
    state_dict = {"layer.weight": MagicMock()}
    saver._gather_full_state_dict = MagicMock(return_value=state_dict)
    model = SimpleNamespace()
    accelerator = MagicMock()
    accelerator.unwrap_model.return_value = model
    args = SimpleNamespace(should_save=True, process_index=2, world_size=4)
    output_dir = tmp_path / "ckpt"

    saver.save(
        model=model,
        accelerator=accelerator,
        args=args,
        output_dir=str(output_dir),
        is_fsdp_enabled=True,
    )

    assert output_dir.is_dir()
    saver._gather_full_state_dict.assert_called_once_with(model=model, accelerator=accelerator, is_fsdp_enabled=True)
    ctx = format_cls.call_args.args[0]
    assert ctx.save_directory == Path(output_dir)
    assert ctx.source_model_path == Path("/source/model")
    assert ctx.rank == 2
    assert ctx.world_size == 4
    assert ctx.state_dict is state_dict
    assert format_cls.call_args.kwargs["qparam_names"] == ["weight_clip_val"]
    assert format_cls.call_args.kwargs["algorithm"] == [{"type": "paretoq"}]
    format_instance.prepare_export.assert_called_once_with()
    format_instance.process_module_tensors.assert_called_once_with("", model)
    format_instance.finalize_export.assert_called_once_with(model)
    accelerator.unwrap_model.assert_called_once_with(model, keep_torch_compile=False)
    empty_cache.assert_called_once_with()
    assert log_device_memory.call_count == 3


def test_QATCheckpointSaver_skips_write_when_should_save_false(tmp_path, monkeypatch):
    monkeypatch.setattr(checkpoint_module, "log_device_memory", MagicMock())
    monkeypatch.setattr(checkpoint_module, "empty_device_cache", MagicMock())
    format_cls = MagicMock()
    monkeypatch.setattr(checkpoint_module, "CheckpointSaverFormat", format_cls)
    saver = _saver()
    saver._gather_full_state_dict = MagicMock(return_value={})

    saver.save(
        model=MagicMock(),
        accelerator=MagicMock(),
        args=SimpleNamespace(should_save=False),
        output_dir=str(tmp_path / "ckpt"),
    )

    format_cls.assert_not_called()
    assert (tmp_path / "ckpt").is_dir()


def test_QATCheckpointSaver_releases_device_cache_when_gather_fails(tmp_path, monkeypatch):
    empty_cache = MagicMock()
    monkeypatch.setattr(checkpoint_module, "log_device_memory", MagicMock())
    monkeypatch.setattr(checkpoint_module, "empty_device_cache", empty_cache)
    saver = _saver()
    saver._gather_full_state_dict = MagicMock(side_effect=RuntimeError("gather failed"))

    with pytest.raises(RuntimeError, match="gather failed"):
        saver.save(
            model=MagicMock(),
            accelerator=MagicMock(),
            args=SimpleNamespace(should_save=True),
            output_dir=str(tmp_path / "ckpt"),
        )

    empty_cache.assert_called_once_with()


def test_QATCheckpointSaver_returns_model_state_dict_when_not_fsdp():
    model = MagicMock()
    model.state_dict.return_value = {"w": 1}

    result = _saver()._gather_full_state_dict(model=model, accelerator=MagicMock(), is_fsdp_enabled=False)

    assert result == {"w": 1}
    model.state_dict.assert_called_once_with()


def test_QATCheckpointSaver_uses_accelerator_state_dict_when_fsdp_plugin_absent():
    model = MagicMock()
    accelerator = MagicMock()
    accelerator.state = SimpleNamespace(fsdp_plugin=None)
    accelerator.get_state_dict.return_value = {"w": 2}

    result = _saver()._gather_full_state_dict(model=model, accelerator=accelerator, is_fsdp_enabled=True)

    assert result == {"w": 2}
    accelerator.get_state_dict.assert_called_once_with(model)


def test_QATCheckpointSaver_keeps_full_state_dict_type_when_already_full():
    model = MagicMock()
    plugin = MagicMock()
    plugin.state_dict_type = "FULL_STATE_DICT"
    accelerator = MagicMock()
    accelerator.state = SimpleNamespace(fsdp_plugin=plugin)
    accelerator.get_state_dict.return_value = {"w": 3}

    result = _saver()._gather_full_state_dict(model=model, accelerator=accelerator, is_fsdp_enabled=True)

    assert result == {"w": 3}
    plugin.set_state_dict_type.assert_not_called()
    accelerator.get_state_dict.assert_called_once_with(model)


def test_QATCheckpointSaver_switches_and_restores_fsdp_state_dict_type():
    model = MagicMock()
    plugin = MagicMock()
    plugin.state_dict_type = "SHARDED_STATE_DICT"
    accelerator = MagicMock()
    accelerator.state = SimpleNamespace(fsdp_plugin=plugin)
    accelerator.get_state_dict.return_value = {"w": 4}

    result = _saver()._gather_full_state_dict(model=model, accelerator=accelerator, is_fsdp_enabled=True)

    assert result == {"w": 4}
    assert plugin.set_state_dict_type.call_args_list[0].args == ("FULL_STATE_DICT",)
    assert plugin.set_state_dict_type.call_args_list[1].args == ("SHARDED_STATE_DICT",)


def test_QATCheckpointSaver_gathers_with_current_type_when_switch_fails():
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(checkpoint_module, "get_logger", lambda: MagicMock())
    model = MagicMock()
    plugin = MagicMock()
    plugin.state_dict_type = "SHARDED_STATE_DICT"
    plugin.set_state_dict_type.side_effect = RuntimeError("unsupported")
    accelerator = MagicMock()
    accelerator.state = SimpleNamespace(fsdp_plugin=plugin)
    accelerator.get_state_dict.return_value = {"w": 5}

    result = _saver()._gather_full_state_dict(model=model, accelerator=accelerator, is_fsdp_enabled=True)

    assert result == {"w": 5}
    accelerator.get_state_dict.assert_called_once_with(model)
    monkeypatch.undo()


def test_QATCheckpointSaver_keeps_gathered_state_dict_when_restore_fails():
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(checkpoint_module, "get_logger", lambda: MagicMock())
    model = MagicMock()
    plugin = MagicMock()
    plugin.state_dict_type = "SHARDED_STATE_DICT"
    plugin.set_state_dict_type.side_effect = [None, RuntimeError("restore failed")]
    accelerator = MagicMock()
    accelerator.state = SimpleNamespace(fsdp_plugin=plugin)
    accelerator.get_state_dict.return_value = {"w": 6}

    result = _saver()._gather_full_state_dict(model=model, accelerator=accelerator, is_fsdp_enabled=True)

    assert result == {"w": 6}
    monkeypatch.undo()


def test_QATCheckpointSaver_uses_zero_rank_and_no_source_when_args_omit_them(tmp_path, monkeypatch):
    monkeypatch.setattr(checkpoint_module, "log_device_memory", MagicMock())
    monkeypatch.setattr(checkpoint_module, "empty_device_cache", MagicMock())
    format_instance = MagicMock()
    format_cls = MagicMock(return_value=format_instance)
    monkeypatch.setattr(checkpoint_module, "CheckpointSaverFormat", format_cls)
    saver = _saver(source_model_path=None)
    saver._gather_full_state_dict = MagicMock(return_value={})

    saver.save(
        model=MagicMock(),
        accelerator=MagicMock(unwrap_model=MagicMock(return_value=MagicMock())),
        args=SimpleNamespace(should_save=True),
        output_dir=str(tmp_path / "ckpt"),
    )

    ctx = format_cls.call_args.args[0]
    assert ctx.rank == 0
    assert ctx.world_size == 1
    assert ctx.source_model_path is None
