#!/usr/bin/env python
# -*- coding: UTF-8 -*-

import importlib


def test_cli_train_package_imports_when_loaded():
    package = importlib.import_module("msmodelslim.cli.train")

    assert package.__name__ == "msmodelslim.cli.train"
    assert package.__path__
