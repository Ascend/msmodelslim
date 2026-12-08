#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
-------------------------------------------------------------------------
Copyright (c) 2026 Huawei Technologies Co., Ltd.
msmodelslim is licensed under Mulan PSL v2.
You can use this software according to the terms and conditions of the Mulan PSL v2.
You may obtain a copy of Mulan PSL v2 at:
         http://license.coscl.org.cn/MulanPSL2
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
See the Mulan PSL v2 for more details.
-------------------------------------------------------------------------
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from torch import nn
from transformers import PreTrainedTokenizerBase

from msmodelslim.utils.exception import UnsupportedError


class ITrainModelLoader(ABC):
    """任务无关的训练资源加载协议：tokenizer 与可训练模型。

    由模型 adapter 实现；``CoreTrainer`` 通过本接口加载资源。
    QAT 专属行为（如 ``use_cache=False``、算法注入）不属于本协议。
    """

    @abstractmethod
    def load_tokenizer_for_train(self, model_max_length: int) -> PreTrainedTokenizerBase:
        """按训练配置的 ``model_max_length`` 加载 tokenizer。"""
        raise UnsupportedError(
            f"{self.__class__.__name__} does not support load_tokenizer_for_train",
            action="Please implement load_tokenizer_for_train on the model adapter.",
        )

    @abstractmethod
    def load_model_for_train(self) -> nn.Module:
        """加载可训练模型（不含 ``device_map``，设备放置由 Accelerate 负责）。"""
        raise UnsupportedError(
            f"{self.__class__.__name__} does not support load_model_for_train",
            action="Please implement load_model_for_train on the model adapter.",
        )


__all__ = ["ITrainModelLoader"]
