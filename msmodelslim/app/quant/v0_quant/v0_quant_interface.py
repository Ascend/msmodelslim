#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
-------------------------------------------------------------------------
This file is part of the MindStudio project.
Copyright (c) 2025 Huawei Technologies Co.,Ltd.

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

from abc import abstractmethod
from typing import Any, List

from torch import nn

from msmodelslim.core.const import DeviceType
from msmodelslim.model import IModel
from msmodelslim.utils.exception import UnsupportedError


class V0QuantInterface(IModel):
    """V0（modelslim_v0）量化的模型适配接口。

    继承 IModel；V0 不按 runner 细粒度调度推理，只需处理数据集与加载模型，其余由模型自身完成。
    """

    @abstractmethod
    def handle_dataset(self, dataset: Any, device: DeviceType = DeviceType.NPU) -> List[Any]:
        """
        Handle the dataset for model inference.
        The dataset should be converted into a List of data
            that can be directly used for model inference(model(*data) or model(**data)).
        Returns:
            List[Any]: The processed dataset.
        """
        raise UnsupportedError(
            "This model does not support generate dataset.",
            action="Please implement handle_dataset in V0QuantInterface.",
        )

    @abstractmethod
    def handle_dataset_by_batch(self, dataset: Any, batch_size: int, device: DeviceType = DeviceType.NPU) -> List[Any]:
        """
        Handle the dataset for model inference with certain batch size.
        The dataset should be converted into a List of data
            that can be directly used for model inference(model(*data) or model(**data)).
        Returns:
            List[Any]: The processed dataset.
        """
        raise UnsupportedError(
            "This model does not support generate dataset by batch.",
            action="Please implement handle_dataset_by_batch in V0QuantInterface.",
        )

    @abstractmethod
    def load_model(self, device: DeviceType = DeviceType.NPU) -> nn.Module:
        """
        Load the model to specified device.
        After loading, the model should be ready for inference.

        Returns:
            nn.Module: The loaded model.
        """
        raise UnsupportedError(
            "This model does not support load model to specified device and torch dtype.",
            action="Please implement load_model in V0QuantInterface.",
        )

    def uses_image_calib(self) -> bool:
        """Whether this adapter needs the VLM-aware dataset loader.

        The loader still determines the actual sample modality from dataset
        contents; this hook only participates in upper-layer dependency wiring.
        """
        return False

    def modelslim_v0_save_postprocess(self, save_directory: str) -> None:
        """Optional hook after Calibrator.save and copy_files. Default is a no-op."""
        return
