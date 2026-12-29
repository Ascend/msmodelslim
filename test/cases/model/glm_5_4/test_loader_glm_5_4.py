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

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from msmodelslim.model.glm_5_4.loader import Glm54AdapterLoader
from msmodelslim.model.glm_5_4.model_adapter import GLM54ModelAdapter
from msmodelslim.utils.exception import InvalidModelError


class TestGlm54AdapterLoader(unittest.TestCase):
    def test_load_returns_glm54_adapter_when_given_glm54_model_type(self):
        model_path = Path("/fake/path")
        with patch.object(GLM54ModelAdapter, "__init__", return_value=None) as init:
            result = Glm54AdapterLoader().load("GLM-5.4", model_path, trust_remote_code=False)
        self.assertIsInstance(result, GLM54ModelAdapter)
        init.assert_called_once_with(model_type="GLM-5.4", model_path=model_path, trust_remote_code=False)

    def test_config_loads_when_glm_loop_is_unregistered(self):
        payload = {
            "model_type": "glm_loop",
            "image_token_id": 7,
            "text_config": {
                "model_type": "glm_loop_text",
                "hidden_size": 32,
                "num_hidden_layers": 3,
                "dtype": "bfloat16",
                "rope_parameters": {"rope_theta": 10000.0, "mrope_section": [4, 2, 2]},
            },
            "vision_config": {"hidden_size": 16, "depth": 1},
        }
        with tempfile.TemporaryDirectory() as directory:
            config_path = Path(directory) / "config.json"
            config_path.write_text(json.dumps(payload), encoding="utf-8")
            adapter = GLM54ModelAdapter.__new__(GLM54ModelAdapter)
            adapter.model_path = Path(directory)
            with patch(
                "msmodelslim.model.glm_5_4.model_adapter.SafeGenerator.get_config_from_pretrained",
                side_effect=InvalidModelError("glm_loop is not registered"),
            ):
                config = adapter._load_config(trust_remote_code=False)
        self.assertEqual(config.model_type, "glm_loop")
        self.assertEqual(config.text_config.hidden_size, 32)
        self.assertEqual(config.text_config.rope_parameters["mrope_section"], [4, 2, 2])
        self.assertIsNone(config.vision_config.swiglu_limit)
        self.assertEqual(config.dtype, "bfloat16")


if __name__ == "__main__":
    unittest.main()
