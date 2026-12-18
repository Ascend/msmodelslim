# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# msmodelslim is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

from collections.abc import Callable, Mapping, Sequence
from typing import Optional

from msmodelslim.core.graph import AdapterConfig
from msmodelslim.core.quantization_schema.prquant import PRQUANT_WEIGHT_SCHEME
from msmodelslim.utils.exception import SchemaValidateError


def _build_expansion_plan(
    selected: Sequence[AdapterConfig],
    groups: Mapping[str, tuple[Optional[int], set[str]]],
    top_n: int,
    matches_target: Callable[[str], bool],
) -> tuple[dict[str, int], dict[str, tuple[int, int]]]:
    """Return the expected down widths and model configuration updates."""
    block_size = PRQUANT_WEIGHT_SCHEME.dtype.mx_finfo.block_size
    if top_n <= 0 or top_n % block_size:
        raise SchemaValidateError(
            f"Expanded PRQuant requires top_n to be a positive multiple of {block_size}, got {top_n}.",
            action="Choose a block-aligned top_n, or use export_mode='dual_branch'.",
        )
    if any(config.mapping.source is None for config in selected):
        raise SchemaValidateError(
            "Expanded PRQuant requires fused Up-Down subgraphs.",
            action="Select targets with upstream gate and up projections, or use export_mode='dual_branch'.",
        )
    selected_names = {config.mapping.targets[0] for config in selected}
    widths = {}
    dimensions = {}
    for config_key, (width, all_names) in groups.items():
        names = {name for name in all_names if matches_target(name)}
        if not names:
            continue
        if not isinstance(width, int) or width <= 0 or width % block_size:
            raise SchemaValidateError(
                f"Expanded PRQuant requires a positive input width aligned to {block_size} for {config_key!r}. "
                f"Got input width {width}.",
                action="Use export_mode='dual_branch' for incompatible model widths.",
            )
        if names != all_names:
            raise SchemaValidateError(
                f"Expanded PRQuant must select all projections sharing {config_key!r}.",
                action="Include the full projection group, or use export_mode='dual_branch' for partial selection.",
            )
        dimensions[config_key] = (width, width + min(top_n, width))
        widths.update(dict.fromkeys(names, width))
    duplicate_targets = len(selected_names) != len(selected)
    mismatched_names = widths.keys() ^ selected_names
    if duplicate_targets or mismatched_names:
        if duplicate_targets:
            message = "The PRQuant model adapter supplies duplicate expansion targets."
        else:
            name = min(mismatched_names)
            issue = "missing" if name in widths else "unexpected"
            message = f"Expanded PRQuant found a {issue} up-down mapping for {name!r}."
        raise SchemaValidateError(
            message,
            action="Check that the model adapter's subgraph configuration matches its expansion groups.",
        )
    if not widths:
        raise SchemaValidateError(
            "PRQuant did not select any projection groups for expanded export.",
            action="Check include/exclude patterns and the adapter's up-down subgraph configuration.",
        )
    return widths, dimensions
