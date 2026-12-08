# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# msmodelslim is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from msmodelslim.utils.logging import get_logger


class DatasetCacheReader:
    """Load a tokenized DatasetDict from the on-disk cache when available."""

    def load(self, path: str | Path) -> Optional[Any]:
        cache_path = Path(path)
        marker = cache_path / "dataset_dict.json"
        if not cache_path.is_dir() or not marker.is_file():
            return None
        try:
            from datasets import load_from_disk

            dataset = load_from_disk(str(cache_path))
        except Exception as exc:
            get_logger().warning("Ignoring unreadable tokenized dataset cache %s: %s", cache_path, exc)
            return None
        get_logger().info("Tokenized dataset cache hit: %s", cache_path)
        return dataset
