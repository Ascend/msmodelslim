# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# msmodelslim is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

from __future__ import division, absolute_import, print_function

from torch import nn as nn

from msmodelslim.pytorch.quant.qat_tools.qat_kia.wrapper import QatModelWrapper
from msmodelslim.pytorch.quant.qat_tools.common.abstract_class import CompressModelWrapper
from msmodelslim.pytorch.quant.qat_tools.common.config import Config


class ModelWrapperFactory(object):
    @staticmethod
    def create_model_wrapper(wrapper_type: str,
                             model: nn.Module,
                             cfg: Config = None,
                             logger=None,
                             dummy_input=None,
                             **kwargs) -> CompressModelWrapper:
        if wrapper_type.lower() == 'aqt':
            return QatModelWrapper(model, cfg=cfg, logger=logger, dummy_input=dummy_input)
        else:
            raise NotImplementedError(f'{wrapper_type} wrapper is not supported')
