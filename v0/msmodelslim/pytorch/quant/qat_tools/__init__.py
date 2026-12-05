# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# msmodelslim is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

__all__ = ['qsin_qat', 'save_qsin_qat_model', 'QatConfig', 'get_logger', 'GISGD', 'QatModelWrapper', 'GraphOpt'] + \
          ['kl_loss', 'dkd_loss', 'rkd_loss', 'sckd_loss']

from .qat_kia.kd import kl_loss, dkd_loss, rkd_loss, sckd_loss
from .qat_kia.GISGD import GISGD
from .qat_kia.graph_opt import GraphOpt
from .compressor import qsin_qat, save_qsin_qat_model
from .qat_kia.wrapper import QatModelWrapper
from .compression.qat.qat_config import QatConfig


