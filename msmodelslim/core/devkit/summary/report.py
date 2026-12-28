#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
-------------------------------------------------------------------------
This file is part of the MindStudio project.
Copyright (c) 2026 Huawei Technologies Co.,Ltd.

MindStudio is licensed under Mulan PSL v2.
You can use this software according to the terms and conditions of the Mulan PSL v2.
You may obtain a copy of Mulan PSL v2 at:

         http://license.coscl.org.cn/MulanPSL2

THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
See the Mulan PSL v2 for more details.
-------------------------------------------------------------------------
"""

from typing import Any, Dict, Iterable, List, Optional

from msmodelslim.utils.distributed import is_rank_zero
from msmodelslim.utils.logging import get_logger

from .base_summary import BaseSummary
from .state import SUMMARY_LOGGER_NAME, SummaryStateProtocol

logger = get_logger(SUMMARY_LOGGER_NAME)


def finish_summaries(
    summaries: Iterable[BaseSummary],
    state: Optional[SummaryStateProtocol],
    title: str = "SUMMARY",
) -> Dict[str, Any]:
    """收尾一组 summary：逐个聚合/格式化，并在 rank 0 统一打印汇总行。"""
    values: Dict[str, Any] = {}
    lines: List[str] = []
    for summary in summaries:
        result = summary.finish(state)
        if result is None:
            continue
        values[result.key] = result.value
        if result.line is not None:
            lines.append(result.line)
    if is_rank_zero():
        _log_result(title, lines)
    return values


def _log_result(title: str, lines: List[str]) -> None:
    if not lines:
        return
    header = "==================== %s ====================" % title
    logger.info(header)
    for line in lines:
        logger.info(line)
    logger.info("=" * len(header))
