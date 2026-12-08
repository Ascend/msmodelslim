#!/usr/bin/env python
# -*- coding: UTF-8 -*-

import msmodelslim.infra.dataset_loader as loader_pkg
from msmodelslim.infra.dataset_loader.train_jsonl_dataset_loader import TrainJsonlDatasetLoader


def test_dataset_loader_package_exports_train_loader_when_imported():
    assert loader_pkg.TrainJsonlDatasetLoader is TrainJsonlDatasetLoader
    assert "TrainJsonlDatasetLoader" in loader_pkg.__all__
