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

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from msmodelslim.core.const import DeviceType
from msmodelslim.infra.dataset_loader.vlm_dataset_loader import VlmCalibSample
from msmodelslim.model.glm_5_4.model import _scatter_features
from msmodelslim.model.glm_5_4.model_adapter import GLM54ModelAdapter
from msmodelslim.utils.exception import InvalidDatasetError, InvalidModelError


class _Processor:
    def __init__(self, input_ids):
        self.input_ids = input_ids

    def apply_chat_template(self, messages, **kwargs):
        del messages, kwargs
        return {
            "input_ids": self.input_ids,
            "attention_mask": torch.ones_like(self.input_ids),
            "pixel_values": torch.ones(2, 3),
            "image_grid_thw": torch.tensor([[1, 1, 2]]),
            "mm_token_type_ids": torch.tensor([[0, 1, 0]]),
        }


def _adapter():
    adapter = GLM54ModelAdapter.__new__(GLM54ModelAdapter)
    adapter.model_path = "/glm-5.4"
    adapter.trust_remote_code = False
    adapter.config = SimpleNamespace(image_token_id=99)
    adapter._processor = None
    return adapter


class TestGlm54CalibrationDataset(unittest.TestCase):
    def test_text_samples_stay_on_tokenizer_path(self):
        adapter = _adapter()
        with patch.object(adapter, "_get_tokenized_data", return_value=["tokenized"]) as tokenize:
            result = adapter.handle_dataset(["hello"], DeviceType.CPU)
        tokenize.assert_called_once_with(["hello"], DeviceType.CPU)
        self.assertEqual(result, ["tokenized"])

    def test_vlm_text_uses_tokenizer_without_vision_config(self):
        adapter = _adapter()
        adapter.config = SimpleNamespace()
        with (
            patch.object(adapter, "_load_processor") as load_processor,
            patch.object(adapter, "_get_tokenized_data", return_value=["tokenized"]) as tokenize,
        ):
            result = adapter.handle_dataset([VlmCalibSample(text="hello")], DeviceType.CPU)
        load_processor.assert_not_called()
        tokenize.assert_called_once_with(["hello"], DeviceType.CPU)
        self.assertEqual(result, ["tokenized"])

    def test_vlm_text_rejects_empty_text_audio_and_video(self):
        adapter = _adapter()
        for sample in (
            VlmCalibSample(text="  "),
            VlmCalibSample(text="listen", audio="sample.wav"),
            VlmCalibSample(text="watch", video="sample.mp4"),
        ):
            with self.subTest(sample=sample), self.assertRaises(InvalidDatasetError):
                adapter.handle_dataset([sample], DeviceType.CPU)

    def test_image_text_sample_returns_pixel_values(self):
        adapter = _adapter()
        processor = _Processor(torch.tensor([[1, 99, 2]]))
        sample = VlmCalibSample(text="Describe this image in detail.", image="/tmp/img.png")
        with (
            patch.object(adapter, "_load_processor", return_value=processor),
            patch(
                "msmodelslim.model.glm_5_4.model_adapter.get_valid_read_path",
                return_value="/tmp/img.png",
            ),
        ):
            encoded = adapter.handle_dataset([sample], DeviceType.CPU)
        self.assertEqual(len(encoded), 1)
        self.assertIn("pixel_values", encoded[0])
        self.assertEqual(int((encoded[0]["input_ids"] == 99).sum()), 1)
        self.assertEqual(tuple(encoded[0]["image_grid_thw"].shape), (1, 3))
        self.assertTrue(torch.equal(encoded[0]["mm_token_type_ids"], torch.tensor([[0, 1, 0]])))

    def test_missing_placeholder_is_rejected(self):
        adapter = _adapter()
        processor = _Processor(torch.tensor([[1, 2, 3]]))
        sample = VlmCalibSample(text="Describe this image in detail.", image="/tmp/img.png")
        with (
            patch.object(adapter, "_load_processor", return_value=processor),
            patch(
                "msmodelslim.model.glm_5_4.model_adapter.get_valid_read_path",
                return_value="/tmp/img.png",
            ),
        ):
            with self.assertRaises(InvalidDatasetError):
                adapter.handle_dataset([sample], DeviceType.CPU)

    def test_processor_load_failure_is_explicit(self):
        adapter = _adapter()
        sample = VlmCalibSample(text="Describe this image in detail.", image="/tmp/img.png")
        with (
            patch(
                "msmodelslim.model.glm_5_4.model_adapter.get_valid_read_path", return_value="/local/glm"
            ) as check_dir,
            patch(
                "transformers.AutoProcessor.from_pretrained",
                side_effect=OSError("glm_loop is not registered"),
            ) as load,
        ):
            with self.assertRaises(InvalidModelError):
                adapter.handle_dataset([sample], DeviceType.CPU)

        check_dir.assert_called_once_with(str(adapter.model_path), is_dir=True)
        load.assert_called_once_with("/local/glm", trust_remote_code=False, local_files_only=True)

    def test_scatter_rejects_length_mismatch(self):
        embeds = torch.zeros(1, 3, 4)
        mask = torch.tensor([[False, True, True]])
        features = torch.ones(1, 4)
        with self.assertRaises(ValueError):
            _scatter_features(embeds, mask, features)

    def test_scatter_writes_matching_features(self):
        embeds = torch.zeros(1, 2, 3)
        mask = torch.tensor([[True, False]])
        features = torch.tensor([[1.0, 2.0, 3.0]])
        updated = _scatter_features(embeds, mask, features)
        self.assertTrue(torch.equal(updated[0, 0], features[0]))
        self.assertTrue(torch.equal(updated[0, 1], torch.zeros(3)))


if __name__ == "__main__":
    unittest.main()
