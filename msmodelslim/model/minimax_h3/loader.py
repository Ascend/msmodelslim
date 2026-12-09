# -*- coding: UTF-8 -*-

from msmodelslim.model.plugin_factory.base_loader import BaseModelAdapterLoader


class MiniMaxH3AdapterLoader(BaseModelAdapterLoader):
    ADAPTER_CLASS_PATH = "msmodelslim.model.minimax_h3.model_adapter:MiniMaxH3ModelAdapter"

    def get_adapter_config_class(self):
        from msmodelslim.model.minimax_h3.model_adapter import (
            MiniMaxH3ModelConfig,
        )

        return MiniMaxH3ModelConfig
