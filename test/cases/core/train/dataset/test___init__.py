#!/usr/bin/env python
# -*- coding: UTF-8 -*-

import importlib


def test_train_dataset_package_imports_when_modules_loaded():
    package = importlib.import_module("msmodelslim.core.train.dataset")

    assert package.__name__ == "msmodelslim.core.train.dataset"
    assert package.__path__
