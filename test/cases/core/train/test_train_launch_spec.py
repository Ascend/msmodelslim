#!/usr/bin/env python
# -*- coding: UTF-8 -*-

from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from msmodelslim.core.const import DeviceType
from msmodelslim.core.train.train_launch_spec import TrainLaunchSpec


def _spec(device_indices):
    return TrainLaunchSpec(
        config_path=Path("/cfg.yaml"),
        model_path=Path("/model"),
        model_type="Qwen3-8B",
        save_path=Path("/out"),
        device=DeviceType.CPU,
        device_indices=device_indices,
        master_port="12345",
        log_level="debug",
    )


@pytest.mark.parametrize("indices, expected", [(None, 1), ([], 1), ([0], 1), ([0, 3], 2)])
def test_TrainLaunchSpec_num_processes_matches_device_selection_when_called(indices, expected):
    assert _spec(indices).num_processes == expected


def test_TrainLaunchSpec_defaults_entry_module_when_constructed():
    assert _spec(None).entry_module == "msmodelslim.core.train.rank_worker"


def test_TrainLaunchSpec_rejects_mutation_when_frozen():
    spec = _spec(None)
    with pytest.raises(FrozenInstanceError):
        spec.master_port = "1"
