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

from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

from msmodelslim.utils.exception import SchemaValidateError
from msmodelslim.utils.validation.conversion import convert_to_readable_file


class TrainDatasetConfig(BaseModel):
    """Validated configuration shared by QAT and other supervised trainers."""

    model_config = ConfigDict(extra="forbid")

    train_path: str = Field(
        ...,
        min_length=1,
        description="本地 json/jsonl 训练集文件路径（必填，且须为可读文件）。",
    )
    eval_path: Optional[str] = Field(
        default=None,
        description="独立评估集 json/jsonl。设置后优先使用该文件，忽略 ratio_eval_samples。",
    )
    ratio_eval_samples: float = Field(
        default=0.0,
        description="未设置 eval_path 时，从训练集中划分评估样本的比例，取值 [0, 1)。",
    )
    label_mode: Literal["assistant", "answer"] = Field(
        default="assistant",
        description="assistant: 监督整段 assistant；answer: 只监督 answer: 后的答案。",
    )
    model_max_length: int = Field(
        default=8192,
        gt=0,
        description="模型输入最大序列长度；由 CoreTrainer 应用到 tokenizer 与数据集截断。",
    )

    @field_validator("train_path")
    @classmethod
    def _validate_train_path_readable(cls, value: str) -> str:
        return str(convert_to_readable_file(value.strip(), param_name="dataset.train_path"))

    @field_validator("eval_path")
    @classmethod
    def _validate_eval_path_readable(cls, value: Optional[str]) -> Optional[str]:
        if value is None or not str(value).strip():
            return None
        return str(convert_to_readable_file(str(value).strip(), param_name="dataset.eval_path"))

    @field_validator("ratio_eval_samples")
    @classmethod
    def _validate_ratio_eval_samples(cls, value: Any) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise SchemaValidateError(
                f"dataset.ratio_eval_samples must be a number in [0, 1), got {value!r}",
                action="Please set ratio_eval_samples to a float in [0, 1).",
            )
        ratio = float(value)
        if not 0.0 <= ratio < 1.0:
            raise SchemaValidateError(
                f"dataset.ratio_eval_samples must be in [0, 1), got {ratio}",
                action="Please set ratio_eval_samples to a value in [0, 1); use 0 to disable eval split.",
            )
        return ratio

    @field_validator("label_mode")
    @classmethod
    def _validate_label_mode(cls, value: str) -> str:
        if value not in ("assistant", "answer"):
            raise SchemaValidateError(
                f"dataset.label_mode must be 'assistant' or 'answer', got {value!r}",
                action="Please set dataset.label_mode to assistant or answer.",
            )
        return value
