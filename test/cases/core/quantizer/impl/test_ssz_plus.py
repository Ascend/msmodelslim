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

from unittest import mock

import pytest
import torch

from msmodelslim.core.quantization_schema.api import calculate_qparam, dequantize, fake_quantize, quantize
from msmodelslim.core.quantization_schema.qal.qbase import QDType, QParam, QScheme, QScope, QStorage
from msmodelslim.core.quantizer.base import QConfig
from msmodelslim.core.quantizer.impl.ssz import WeightPerChannelSsz, get_ext_offset, get_ext_scale
from msmodelslim.core.quantizer.impl.ssz_plus import WeightPerChannelSszPlus
from msmodelslim.utils.exception import SchemaValidateError, SpecError


class TestGoldenSectionSszPlus:
    """对称 SSZ Plus 黄金分割 scale 搜索的回归测试。"""

    def test_from_config_return_matching_quantizer_when_method_is_ssz_or_ssz_plus(self):
        from msmodelslim.core.quantizer.base import AutoWeightQuantizer

        legacy = AutoWeightQuantizer.from_config(
            QConfig(dtype="int4", scope="per_channel", method="ssz", symmetric=True)
        )
        optimized = AutoWeightQuantizer.from_config(
            QConfig(dtype="int4", scope="per_channel", method="ssz_plus", symmetric=True)
        )

        assert isinstance(legacy, WeightPerChannelSsz)
        assert not isinstance(legacy, WeightPerChannelSszPlus)
        assert isinstance(optimized, WeightPerChannelSszPlus)

    @staticmethod
    def _make_problem(shape=(32, 5), weight_dtype=torch.float32, q_dtype=QDType.INT8):
        generator = torch.Generator().manual_seed(20261029)
        value = torch.randn(shape, generator=generator, dtype=torch.float32).to(weight_dtype)
        weight = QStorage(QDType.FLOAT, value)
        q_param = calculate_qparam(
            min_val=value.min(dim=0).values,
            max_val=value.max(dim=0).values,
            q_dtype=q_dtype,
            q_scope=QScope.PER_CHANNEL,
            symmetric=True,
        )
        return weight, q_param

    @staticmethod
    def _config(q_dtype=QDType.INT8, ext=None):
        return QConfig(
            dtype=q_dtype.value,
            scope="per_channel",
            method="ssz_plus",
            symmetric=True,
            ext=ext or {},
        )

    @staticmethod
    def _per_channel_mse(weight, q_param, scale):
        q_param.ext["scale"] = scale
        dequant_weight = fake_quantize(weight, q_param).value
        error = (weight.value - dequant_weight).float()
        return error.square().mean(dim=0)

    @pytest.mark.parametrize("q_dtype", [QDType.INT4, QDType.INT8])
    @pytest.mark.parametrize("weight_dtype", [torch.float32, torch.bfloat16])
    def test_search_return_bounded_scales_with_mse_no_higher_than_minmax_when_symmetric(self, q_dtype, weight_dtype):
        from msmodelslim.core.quantizer.impl.ssz_plus import ssz_plus_calculate_qparam

        weight, q_param = self._make_problem(weight_dtype=weight_dtype, q_dtype=q_dtype)
        initial_scale = get_ext_scale(q_param).clone()
        initial_mse = self._per_channel_mse(weight, q_param, initial_scale)
        config = self._config(q_dtype, {"step": 4})

        result = ssz_plus_calculate_qparam(weight, q_param, config=config)
        result_scale = get_ext_scale(result)
        result_mse = self._per_channel_mse(weight, result, result_scale)

        assert result_scale.shape == (weight.value.shape[1],)
        assert result_scale.dtype == initial_scale.dtype
        assert torch.all(torch.isfinite(result_scale))
        assert torch.all(result_scale > 0)
        assert torch.all(result_scale >= initial_scale * 0.5)
        assert torch.all(result_scale <= initial_scale * 2.0)
        assert torch.count_nonzero(get_ext_offset(result)) == 0
        assert torch.all(result_mse <= initial_mse)

    @pytest.mark.parametrize("shape", [(1, 1), (1, 4), (8, 1)])
    def test_search_return_one_scale_and_offset_per_channel_when_weight_has_one_row_or_column(self, shape):
        from msmodelslim.core.quantizer.impl.ssz_plus import ssz_plus_calculate_qparam

        weight, q_param = self._make_problem(shape=shape)
        result = ssz_plus_calculate_qparam(
            weight,
            q_param,
            config=self._config(ext={"step": 2}),
        )
        assert get_ext_scale(result).shape == (shape[1],)
        assert get_ext_offset(result).shape == (shape[1],)

    def test_search_keep_initial_scale_when_channel_weights_are_all_zero(self):
        from msmodelslim.core.quantizer.impl.ssz_plus import ssz_plus_calculate_qparam

        weight, q_param = self._make_problem(shape=(16, 4))
        weight.value[:, 1] = 0
        q_param = calculate_qparam(
            min_val=weight.value.min(dim=0).values,
            max_val=weight.value.max(dim=0).values,
            q_dtype=QDType.INT8,
            q_scope=QScope.PER_CHANNEL,
            symmetric=True,
        )
        initial_scale = get_ext_scale(q_param).clone()
        result = ssz_plus_calculate_qparam(
            weight,
            q_param,
            config=self._config(ext={"step": 3}),
        )
        assert get_ext_scale(result)[1] == initial_scale[1]
        assert torch.all(torch.isfinite(get_ext_scale(result)))

        zero_weight, zero_q_param = self._make_problem(shape=(16, 4))
        zero_weight.value.zero_()
        zero_q_param = calculate_qparam(
            min_val=zero_weight.value.min(dim=0).values,
            max_val=zero_weight.value.max(dim=0).values,
            q_dtype=QDType.INT8,
            q_scope=QScope.PER_CHANNEL,
            symmetric=True,
        )
        zero_initial_scale = get_ext_scale(zero_q_param).clone()
        zero_result = ssz_plus_calculate_qparam(
            zero_weight,
            zero_q_param,
            config=self._config(ext={"step": 2}),
        )
        assert torch.equal(get_ext_scale(zero_result), zero_initial_scale)

    def test_search_evaluate_seven_candidates_when_four_refinements_complete(self):
        from msmodelslim.core.quantizer.impl import ssz_plus as ssz_module

        weight, q_param = self._make_problem()
        real_fake_quantize = ssz_module.fake_quantize
        with mock.patch.object(ssz_module, "fake_quantize", wraps=real_fake_quantize) as fake_quant:
            ssz_module.ssz_plus_calculate_qparam(
                weight,
                q_param,
                config=self._config(ext={"step": 4}),
            )
        assert fake_quant.call_count == 7

    def test_search_evaluate_only_three_candidates_when_initial_interval_has_converged(self):
        from msmodelslim.core.quantizer.impl import ssz_plus as ssz_module

        weight, q_param = self._make_problem()
        # The initial interval has width 1.5e-9, below the fixed absolute tolerance.
        get_ext_scale(q_param).fill_(1e-9)
        with mock.patch.object(ssz_module, "fake_quantize", wraps=ssz_module.fake_quantize) as fake_quant:
            ssz_module.ssz_plus_calculate_qparam(weight, q_param)
        assert fake_quant.call_count == 3

    @pytest.mark.parametrize("left_better", [True, False])
    def test_search_reuse_better_interior_point_when_refining_interval_once(self, left_better):
        from msmodelslim.core.quantizer.impl import ssz_plus as ssz_module

        weight = QStorage(QDType.FLOAT, torch.randn(4, 1))
        q_param = QParam(
            scheme=QScheme(QScope.PER_CHANNEL, QDType.INT8, True),
            ext={"scale": torch.tensor([1.0]), "offset": torch.tensor([0.0])},
        )
        f1, f2 = (1.0, 2.0) if left_better else (2.0, 1.0)
        losses = [torch.tensor([value]) for value in (10.0, f1, f2, 0.5)]
        with mock.patch.object(ssz_module, "_evaluate_scale_mse", side_effect=losses) as evaluate:
            result = ssz_module.ssz_plus_calculate_qparam(
                weight,
                q_param,
                config=self._config(ext={"step": 1}),
            )

        candidates = [call.args[2].item() for call in evaluate.call_args_list]
        assert len(candidates) == 4
        ratio = ssz_module.GOLDEN_SECTION_RATIO
        x1 = 2.0 - ratio * 1.5
        x2 = 0.5 + ratio * 1.5
        expected_next = x2 - ratio * (x2 - 0.5) if left_better else x1 + ratio * (2.0 - x1)
        assert candidates[:3] == pytest.approx([1.0, x1, x2])
        assert candidates[3] == pytest.approx(expected_next)
        assert get_ext_scale(result).item() == pytest.approx(expected_next)

    def test_search_return_initial_scale_when_all_other_candidates_have_higher_mse(self):
        from msmodelslim.core.quantizer.impl import ssz_plus as ssz_module

        weight = QStorage(QDType.FLOAT, torch.randn(4, 1))
        q_param = QParam(
            scheme=QScheme(QScope.PER_CHANNEL, QDType.INT8, True),
            ext={"scale": torch.tensor([1.5]), "offset": torch.tensor([0.0])},
        )
        losses = [torch.tensor([value]) for value in (1.0, 2.0, 3.0, 4.0, 5.0)]
        with mock.patch.object(ssz_module, "_evaluate_scale_mse", side_effect=losses):
            result = ssz_module.ssz_plus_calculate_qparam(
                weight,
                q_param,
                config=self._config(ext={"step": 2}),
            )
        assert get_ext_scale(result).item() == 1.5

    def test_forward_raise_spec_error_when_weight_is_not_initialized(self):
        quantizer = WeightPerChannelSszPlus(self._config())
        with pytest.raises(SpecError, match="No weight was set"):
            quantizer()

    def test_forward_search_transposed_weight_with_ssz_plus_when_called_for_first_time(self):
        from msmodelslim.core.quantizer.impl import ssz_plus as ssz_module

        config = self._config(ext={"step": 3})
        quantizer = WeightPerChannelSszPlus(config)
        weight, _ = self._make_problem(shape=(5, 16))
        quantizer.init_weight(weight)
        with mock.patch.object(
            ssz_module, "ssz_plus_calculate_qparam", wraps=ssz_module.ssz_plus_calculate_qparam
        ) as search:
            quantizer()

        search.assert_called_once()
        assert torch.equal(search.call_args.args[0].value, weight.value.T)
        assert search.call_args.kwargs["config"] is config
        assert quantizer.weight is None

    def test_forward_reuse_quantized_storage_when_called_twice(self):
        quantizer = WeightPerChannelSszPlus(self._config())
        weight, _ = self._make_problem(shape=(5, 16))
        quantizer.init_weight(weight)
        first = quantizer()
        storage = quantizer.get_q_storage()
        with mock.patch.object(quantizer, "calculate_qparam", wraps=quantizer.calculate_qparam) as search:
            second = quantizer()

        search.assert_not_called()
        assert quantizer.get_q_storage() is storage
        assert torch.equal(first, second)

    @pytest.mark.parametrize("q_dtype", [QDType.INT4, QDType.INT8])
    def test_forward_store_codes_matching_returned_scale_when_quantizing_int4_or_int8(self, q_dtype):
        config = self._config(q_dtype, {"step": 3})
        quantizer = WeightPerChannelSszPlus(config)
        original_weight = torch.randn(5, 16, generator=torch.Generator().manual_seed(7))
        quantizer.init_weight(QStorage(QDType.FLOAT, original_weight.clone()))

        forward_weight = quantizer()
        q_param = quantizer.get_q_param()
        storage = quantizer.get_q_storage()
        expected = quantize(QStorage(QDType.FLOAT, original_weight.T), q_param).T
        expected_forward = dequantize(storage.T, q_param).T.value

        assert storage.dtype == expected.dtype
        assert storage.value.shape == expected.value.shape
        assert torch.equal(storage.value, expected.value)
        assert torch.equal(forward_weight, expected_forward)

    @pytest.mark.parametrize("value", [0, -1, 1.5, True])
    def test_validate_ext_config_raise_schema_validate_error_when_step_is_not_a_positive_integer(self, value):
        from msmodelslim.core.quantizer.impl.ssz_plus import ssz_plus_calculate_qparam

        weight, q_param = self._make_problem()
        config = self._config(ext={"step": value})
        with pytest.raises(SchemaValidateError, match="ext.step"):
            ssz_plus_calculate_qparam(weight, q_param, config=config)
        with pytest.raises(SchemaValidateError, match="ext.step"):
            WeightPerChannelSszPlus(config).validate_ext_config()

    def test_scale_interval_converged_return_true_only_when_width_is_within_fixed_tolerance(self):
        from msmodelslim.core.quantizer.impl.ssz_plus import _scale_interval_converged

        # Check both sides of the relative (1e-3) and absolute (1e-8) thresholds.
        upper = torch.tensor([1.0, 1.0, 1e-7, 1e-7])
        lower = upper - torch.tensor([0.99e-3, 1.01e-3, 0.99e-8, 1.01e-8])
        assert _scale_interval_converged(lower, upper).tolist() == [True, False, True, False]

    @pytest.mark.parametrize("name", ["rtol", "atol"])
    def test_search_complete_all_four_refinements_when_legacy_tolerance_override_is_present(self, name):
        from msmodelslim.core.quantizer.impl import ssz_plus as ssz_module

        weight, q_param = self._make_problem()
        config = self._config(ext={"step": 4, name: 1e9})
        WeightPerChannelSszPlus(config).validate_ext_config()
        with mock.patch.object(ssz_module, "fake_quantize", wraps=ssz_module.fake_quantize) as fake_quant:
            ssz_module.ssz_plus_calculate_qparam(weight, q_param, config=config)
        assert fake_quant.call_count == 7
