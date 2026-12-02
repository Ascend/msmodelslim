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

# MiniMax-H3 TextEncoder model adapter.

from msmodelslim.core.const import DeviceType
from msmodelslim.model.plugin_factory.base_loader import BaseModelAdapterLoader
from msmodelslim.model.qwen3_vl.model_adapter import Qwen3VLModelAdapter
from msmodelslim.utils.exception import InvalidModelError
from msmodelslim.utils.logging import get_logger, logger_setter
from msmodelslim.utils.security import get_valid_read_path


@logger_setter()
class MiniMaxH3TextEncoderModelAdapter(  # pylint: disable=too-many-ancestors
    Qwen3VLModelAdapter
):
    """
    MiniMax-H3 FL2VA Text Encoder 量化适配器。

    Text Encoder 为 Qwen3VL（``Qwen3VLForConditionalGeneration``），直接复用
    ``Qwen3VLModelAdapter`` 的逐层加载与前向逻辑，仅返回 MiniMax-H3 pedigree。
    ``--model_path`` 指向 ``MiniMax-H3/FL2VA/text_encoder``。
    """

    def get_model_pedigree(self) -> str:
        return "minimax_h3"

    def init_model(self, device: DeviceType = DeviceType.NPU):
        """
        Qwen3VL 文本编码器加载（MiniMax-H3 专用覆盖）。

        复刻 ``Qwen3VLModelAdapter.init_model``，但按标准框架模式
        （``model/common/transformers.py``）在 NPU 上使用 ``device_map="auto"``，
        而不是父类写死的 ``device_map="cpu"``，使前向校准在 NPU 上执行。
        仅影响本适配器，不改变共享的 ``qwen3_vl`` 适配器。
        """
        try:
            from transformers import Qwen3VLForConditionalGeneration
        except ImportError as e:
            raise InvalidModelError(
                "Failed to import Qwen3VLForConditionalGeneration. Please install transformers with Qwen3-VL support.",
                action="pip install transformers==4.57.1",
            ) from e

        get_logger().info("Initializing MiniMax-H3 text encoder with v1 framework (layer-wise loading)...")

        global_torch_dtype = self.get_global_model_torch_dtype()

        origin_layers = self.config.text_config.num_hidden_layers
        get_logger().info(
            "Model with %d text layers + %d vision layers", origin_layers, self.config.vision_config.depth
        )

        self.config.text_config.num_hidden_layers = 1
        self.config.use_cache = False

        self.model_path = get_valid_read_path(str(self.model_path), is_dir=True, check_user_stat=True)

        get_logger().info("Loading vision encoder and first text decoder layer...")
        device_map = "auto" if device == DeviceType.NPU else "cpu"
        model = Qwen3VLForConditionalGeneration.from_pretrained(  # nosec B615
            self.model_path,
            config=self.config,
            trust_remote_code=self.trust_remote_code,
            torch_dtype=global_torch_dtype,
            local_files_only=True,
            device_map=device_map,
            attn_implementation="eager",
        ).eval()

        self.config.text_config.num_hidden_layers = origin_layers
        self.config.text_config._attn_implementation = "eager"

        get_logger().info("Loading weights for vision encoder, first decoder layer, and lm_head...")
        state_dict = self._get_state_dict(model)
        state_dict = {k: v.to(global_torch_dtype) for k, v in state_dict.items()}
        missing, _unexpected = model.load_state_dict(state_dict, strict=False)
        if missing:
            get_logger().warning(
                "load_state_dict with strict=False: missing key(s) in state_dict: %s",
                missing,
            )

        if hasattr(model.config.text_config, "num_attention_heads"):
            model.config.num_attention_heads = model.config.text_config.num_attention_heads
        if hasattr(model.config.text_config, "num_key_value_heads"):
            model.config.num_key_value_heads = model.config.text_config.num_key_value_heads

        get_logger().info("Model initialized with %d layers (1 loaded, others will be loaded on-demand)", origin_layers)
        return model


class MiniMaxH3TextEncoderAdapterLoader(BaseModelAdapterLoader):
    ADAPTER_CLASS_PATH = "msmodelslim.model.minimax_h3.text_encoder:MiniMaxH3TextEncoderModelAdapter"
