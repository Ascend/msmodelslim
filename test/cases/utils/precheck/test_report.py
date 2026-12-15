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

from unittest.mock import MagicMock

import pytest

from msmodelslim.utils.config import CONFIG_FILE_PATH
from msmodelslim.utils.exception import EnvError, PrecheckError, SchemaValidateError, SecurityError
from msmodelslim.utils.precheck import PrecheckReport, PrecheckResult, PrecheckStatus
from msmodelslim.utils.precheck import manager as precheck_manager

PRECHECK_ITEM_KEY = "quant_precheck_item"


def test_log_config_skips_logs_by_group(monkeypatch):
    logger = MagicMock()
    monkeypatch.setattr(precheck_manager, "get_logger", lambda: logger)
    report = PrecheckReport(
        (
            PrecheckResult(
                "disk",
                "disk",
                PrecheckStatus.SKIP,
                "removed from quant_precheck_item",
                skippable=True,
                config_skipped=True,
            ),
            PrecheckResult("npu", "NPU:0", PrecheckStatus.SKIP, skippable=True, config_skipped=True),
            PrecheckResult("npu", "NPU:1", PrecheckStatus.SKIP, skippable=True, config_skipped=True),
            PrecheckResult("path.permission", "model_path_readable", PrecheckStatus.PASS),
        ),
        precheck_item_key=PRECHECK_ITEM_KEY,
    )

    report.log_config_skips()

    info_messages = [call.args[0] % call.args[1:] for call in logger.info.call_args_list]
    assert info_messages == [
        "disk skipped; if you want this check, add disk to %s in %s" % (PRECHECK_ITEM_KEY, CONFIG_FILE_PATH),
        "npu skipped; if you want this check, add npu to %s in %s" % (PRECHECK_ITEM_KEY, CONFIG_FILE_PATH),
    ]
    logger.warning.assert_not_called()


def test_raise_if_failed_returns_when_no_failure():
    report = PrecheckReport(
        (PrecheckResult("path.permission", "model_path", PrecheckStatus.PASS),), precheck_item_key=PRECHECK_ITEM_KEY
    )

    report.raise_if_failed()


def test_raise_if_failed_reraises_single_parameter_error():
    error = SchemaValidateError("quant_type must be a QuantType", action="use QuantType")
    report = PrecheckReport(
        (
            PrecheckResult(
                "quant.arguments",
                "quant.arguments",
                PrecheckStatus.FAIL,
                "quant_type must be a QuantType",
                "use QuantType",
                error=error,
            ),
        ),
        precheck_item_key=PRECHECK_ITEM_KEY,
    )

    with pytest.raises(SchemaValidateError) as exc_info:
        report.raise_if_failed()

    assert exc_info.value is error


def test_raise_if_failed_reraises_single_environment_error():
    error = EnvError("no space left", action="free space")
    report = PrecheckReport(
        (
            PrecheckResult(
                "disk", "disk", PrecheckStatus.FAIL, "no space left", "free space", skippable=True, error=error
            ),
        ),
        precheck_item_key=PRECHECK_ITEM_KEY,
    )

    with pytest.raises(EnvError) as exc_info:
        report.raise_if_failed()

    assert exc_info.value is error


def test_raise_if_failed_aggregates_mixed_failures_as_precheck_error():
    report = PrecheckReport(
        (
            PrecheckResult(
                "disk",
                "disk",
                PrecheckStatus.FAIL,
                "no space left",
                "free space",
                skippable=True,
                error=EnvError("no space left", action="free space"),
            ),
            PrecheckResult(
                "quant.arguments",
                "quant.arguments",
                PrecheckStatus.FAIL,
                "bad argument",
                "fix argument",
                error=SchemaValidateError("bad argument", action="fix argument"),
            ),
        ),
        precheck_item_key=PRECHECK_ITEM_KEY,
    )

    with pytest.raises(PrecheckError) as exc_info:
        report.raise_if_failed()

    assert str(exc_info.value) == (
        "Code: 304, Message: Precheck failed\n"
        "disk: [EnvError] Code: 100, Message: no space left, TIP: free space\n"
        "quant.arguments: [SchemaValidateError] Code: 203, Message: bad argument, TIP: fix argument\n"
        "TIP: remove disk from %s in %s to skip" % (PRECHECK_ITEM_KEY, CONFIG_FILE_PATH)
    )


def test_raise_if_failed_lists_each_failure_with_its_own_exception():
    report = PrecheckReport(
        (
            PrecheckResult(
                "path.permission",
                "model_path_readable",
                PrecheckStatus.FAIL,
                "The path /home/mnt doesn't exist or not a directory.",
                "Please make sure the path exists and is a directory.",
                error=SecurityError(
                    "The path /home/mnt doesn't exist or not a directory.",
                    action="Please make sure the path exists and is a directory.",
                ),
            ),
            PrecheckResult(
                "npu",
                "NPU:3",
                PrecheckStatus.FAIL,
                "NPU:3 free memory 0.73/29.49 GB, free ratio 0.02 below threshold 0.90",
                "Please switch to another card or wait for the running task to finish",
                skippable=True,
                error=EnvError(
                    "NPU:3 free memory 0.73/29.49 GB, free ratio 0.02 below threshold 0.90",
                    action="Please switch to another card or wait for the running task to finish",
                ),
            ),
        ),
        precheck_item_key=PRECHECK_ITEM_KEY,
    )

    with pytest.raises(PrecheckError) as exc_info:
        report.raise_if_failed()

    assert str(exc_info.value) == (
        "Code: 304, Message: Precheck failed\n"
        "model_path_readable: [SecurityError] Code: 204, Message: The path /home/mnt doesn't exist or not a "
        "directory., "
        "TIP: Please make sure the path exists and is a directory.\n"
        "NPU:3: [EnvError] Code: 100, Message: NPU:3 free memory 0.73/29.49 GB, "
        "free ratio 0.02 below threshold 0.90, "
        "TIP: Please switch to another card or wait for the running task to finish\n"
        "TIP: remove npu from %s in %s to skip" % (PRECHECK_ITEM_KEY, CONFIG_FILE_PATH)
    )


def test_raise_if_failed_uses_precheck_error_for_multiple_environment_failures():
    report = PrecheckReport(
        (
            PrecheckResult(
                "disk",
                "disk",
                PrecheckStatus.FAIL,
                "no space left",
                "free space",
                skippable=True,
                error=EnvError("no space left"),
            ),
            PrecheckResult(
                "npu",
                "NPU:0",
                PrecheckStatus.FAIL,
                "card occupied",
                "switch card",
                skippable=True,
                error=EnvError("card occupied"),
            ),
        ),
        precheck_item_key=PRECHECK_ITEM_KEY,
    )

    with pytest.raises(PrecheckError) as exc_info:
        report.raise_if_failed()

    message = str(exc_info.value)
    assert "NPU:0: [EnvError] Code: 100, Message: card occupied" in message
    assert "remove disk, npu from %s" % PRECHECK_ITEM_KEY in message


def test_raise_if_failed_wraps_unexpected_exception_as_precheck_error():
    report = PrecheckReport(
        (PrecheckResult("custom", "custom", PrecheckStatus.FAIL, "boom", error=RuntimeError("boom")),),
        precheck_item_key=PRECHECK_ITEM_KEY,
    )

    with pytest.raises(PrecheckError) as exc_info:
        report.raise_if_failed()

    assert str(exc_info.value) == "Code: 304, Message: Precheck failed\ncustom: boom"


def test_raise_if_failed_attaches_all_failures_when_aggregating():
    report = PrecheckReport(
        (
            PrecheckResult(
                "disk",
                "disk",
                PrecheckStatus.FAIL,
                "no space left",
                "free space",
                skippable=True,
                error=EnvError("no space left"),
            ),
            PrecheckResult(
                "npu",
                "NPU:0",
                PrecheckStatus.FAIL,
                "card occupied",
                "switch card",
                skippable=True,
                error=EnvError("card occupied"),
            ),
        ),
        precheck_item_key=PRECHECK_ITEM_KEY,
    )

    with pytest.raises(PrecheckError) as exc_info:
        report.raise_if_failed()

    failures = exc_info.value.precheck_failures
    assert [item.check_id for item in failures] == ["disk", "NPU:0"]
    assert [type(item.error).__name__ for item in failures] == ["EnvError", "EnvError"]
    assert [item.suggestion for item in failures] == ["free space", "switch card"]


def test_raise_if_failed_attaches_failures_when_reraising_single_error():
    error = SchemaValidateError("bad argument")
    report = PrecheckReport(
        (PrecheckResult("quant.arguments", "quant.arguments", PrecheckStatus.FAIL, "bad argument", error=error),),
        precheck_item_key=PRECHECK_ITEM_KEY,
    )

    with pytest.raises(SchemaValidateError) as exc_info:
        report.raise_if_failed()

    assert exc_info.value is error
    assert [item.check_id for item in exc_info.value.precheck_failures] == ["quant.arguments"]
