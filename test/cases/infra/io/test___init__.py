#!/usr/bin/env python
# -*- coding: UTF-8 -*-

import msmodelslim.infra.io as io_pkg
from msmodelslim.infra.io.dataset_cache_reader import DatasetCacheReader
from msmodelslim.infra.io.dataset_cache_writer import DatasetCacheWriter


def test_io_package_exports_dataset_cache_types_when_imported():
    assert io_pkg.DatasetCacheReader is DatasetCacheReader
    assert io_pkg.DatasetCacheWriter is DatasetCacheWriter
    assert "DatasetCacheReader" in io_pkg.__all__
    assert "DatasetCacheWriter" in io_pkg.__all__
