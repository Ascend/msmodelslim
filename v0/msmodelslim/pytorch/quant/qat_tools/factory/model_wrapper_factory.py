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

from ascend_utils.common.security import check_type
from msmodelslim.pytorch.quant.qat_tools.qat_kia.wrapper import QatModelWrapper
from msmodelslim.pytorch.quant.qat_tools.common.abstract_class import CompressModelWrapper


class ModelWrapperFactory(object):
    @staticmethod
    def create_model_wrapper(wrapper_type,
                             model,
                             cfg=None,
                             logger=None) -> CompressModelWrapper:
        check_type(wrapper_type, str, param_name="wrapper_type")
        check_type(model, nn.Module, param_name="model")
        if wrapper_type.lower() == 'qat':
            return QatModelWrapper(model, cfg=cfg, logger=logger)
        else:
            raise NotImplementedError(f'{wrapper_type} wrapper is not supported')
