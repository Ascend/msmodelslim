#!/usr/bin/env python
# -*- coding: UTF-8 -*-

import msmodelslim.core.train as train_pkg


def test_train_package_exports_public_building_blocks_when_imported():
    expected = {
        "AccelerateLaunchCommand",
        "CoreTrainer",
        "ITrainModelLoader",
        "TrainConfig",
        "TrainDatasetConfig",
        "TrainLauncher",
        "TrainLaunchSpec",
        "TrainerParts",
        "WORKER_LOG_LEVEL_ENV",
    }

    assert set(train_pkg.__all__) == expected
    assert all(hasattr(train_pkg, name) for name in expected)


def test_train_package_removes_legacy_task_exports_when_imported():
    for legacy_name in ("QATLoadInterface", "CoreTrainTask", "QATConfig", "TrainingArgumentsConfig"):
        assert not hasattr(train_pkg, legacy_name)
