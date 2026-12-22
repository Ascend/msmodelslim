# coding=utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# msmodelslim is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
"""Self-developed msmodelslim adapter for the step5_preview (Step-5-Preview-VL) model.

Implements the pipeline (ModelSlimPipelineInterfaceV1), model info, smooth
(IterSmooth / FlexSmooth) and QuaRot interfaces against a from-scratch
TP=1 / plain-``nn.Linear`` port of the model (see ``model.py``, ``vision.py``).

The 611G checkpoint is processed layer-by-layer: ``init_model`` builds a 1-layer
skeleton plus the (small) shared tensors, and ``generate_decoder_layer`` loads
each decoder layer's weights on demand from the safetensors shards (fp8 experts
are dequantised to bf16 and unpacked into per-expert ``nn.Linear``).
"""

# pylint: disable=too-many-lines  # full step5_preview adapter (cf. qwen3_5_moe/model_adapter.py)

from __future__ import annotations

import os
import json
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Generator, List, Tuple
from unittest.mock import patch
from .model import (
    _EffectiveRMSNorm,
    Step5VLConfig,
    Step5ForConditionalGeneration,
    Step5DecoderLayer,
    resolve_expert_ep_range,
)
from .weights import Step5WeightLoader

import torch
from torch import nn
import torch.distributed as dist
from transformers import AutoTokenizer

from msmodelslim.core.base.protocol import ProcessRequest
from msmodelslim.core.const import DeviceType
from msmodelslim.core.graph import AdapterConfig, MappingConfig
from msmodelslim.model.base import BaseModelAdapter
from msmodelslim.model.common.layer_wise_forward import (
    generated_decoder_layer_visit_func,
    TransformersForwardBreak,
)
from msmodelslim.model.interface_hub import (
    ModelInfoInterface,
    ModelSlimPipelineInterfaceV1,
    FlexSmoothQuantInterface,
    IterSmoothInterface,
)
from msmodelslim.core.runner.optional_interface import LayerWiseOffloadOptionalInterface
from msmodelslim.core.quantization_format.ascendV1_format.save.interface import (  # pylint: disable=no-name-in-module
    AscendV1SaveInterface,
)
from msmodelslim.utils.exception import InvalidModelError
from msmodelslim.utils.logging import logger_setter, get_logger


def _repack_step5_experts_packed(save_directory: str) -> int:
    """Fuse per-expert 2-D expert tensors/keys into vLLM step5's packed 3-D form.

    v6.10: single-pass algorithm (port of repk83) + progress logging + local spool
    auto-selection. Every shard is read exactly ONCE: non-expert tensors stream into
    rest__<shard> files while expert tensors spool to a scratch dir; then each
    (layer, proj, suffix) group is stacked into one fused 3-D tensor file, the
    index/description are rewritten, and originals no longer referenced are deleted.
    Spool preference: $REPK_SPOOL if set, else <save_dir>/.repack_spool, BUT if
    the system temp dir has >200GB free and save_dir's filesystem is a network
    mount (nfs/fuse), a fresh mkdtemp() spool under it is used instead.
    Progress: one line per 8 shards and
    per 64 groups, plus totals. Returns the number of fused tensors.
    """
    import re
    import shutil
    import time
    from concurrent.futures import ThreadPoolExecutor
    from safetensors.torch import save_file as _sf_save

    t0 = time.time()
    lg = get_logger()
    idx_path = os.path.join(save_directory, "quant_model_weights.safetensors.index.json")
    if not os.path.exists(idx_path):
        lg.info("[REPACK] no index at %s -> skip", save_directory)
        return 0
    with open(idx_path, encoding="utf-8") as f:
        index = json.load(f)
    wmap = index["weight_map"]
    pat = re.compile(
        r"^model\.layers\.(?P<layer>\d+)\.moe\.experts\.(?P<eid>\d+)\."
        r"(?P<proj>gate_proj|up_proj|down_proj)(?P<suffix>\.weight(?:_scale)?)$"
    )
    expert_keys = [k for k in wmap if pat.match(k)]
    lg.info("[REPACK] start: %d index keys, %d per-expert keys", len(wmap), len(expert_keys))
    if not expert_keys:
        lg.info("[REPACK] nothing to fuse (already packed?)")
        return 0

    spool = os.environ.get("REPK_SPOOL", "")
    if not spool:
        spool = os.path.join(save_directory, ".repack_spool")
        try:
            with open("/proc/mounts", encoding="utf-8") as mf:
                mounts = mf.read()
            sd = os.path.realpath(save_directory)
            on_net = False
            best = ""
            for line in mounts.splitlines():
                parts = line.split()
                if len(parts) >= 3 and sd.startswith(parts[1]):
                    if len(parts[1]) >= len(best):
                        best = parts[1]
                        on_net = parts[2] in ("nfs", "nfs4", "fuse", "fuseblk", "cifs", "glusterfs")
            tdir = tempfile.gettempdir()
            tfree = shutil.disk_usage(tdir).free if os.path.isdir(tdir) else 0
            if on_net and tfree > 200 * 2**30:
                spool = tempfile.mkdtemp(prefix="repack_spool_")
                lg.info("[REPACK] save dir on network mount -> spool switched to local: %s", spool)
        except Exception:  # nosec B110 - best-effort mount probe, keep save-dir spool
            pass
    spool = spool.replace("\u200b", "")
    shutil.rmtree(spool, ignore_errors=True)
    os.makedirs(spool, exist_ok=True)
    lg.info("[REPACK] spool=%s threads=%s", spool, os.environ.get("REPK_THREADS", "6"))

    by_shard = defaultdict(list)
    for k, v in wmap.items():
        by_shard[v].append(k)

    done_shards = [0]

    def _do_shard(shard):
        from safetensors import safe_open

        path = os.path.join(save_directory, shard)
        if shard.startswith(("fused__", "rest__")) or not os.path.exists(path):
            return 0
        rest = {}
        n_exp = 0
        with safe_open(path, framework="pt") as z:
            for k in by_shard[shard]:
                m = pat.match(k)
                if m is None:
                    try:
                        rest[k] = z.get_tensor(k)
                    except Exception:
                        rest[k] = None
                    continue
                t = z.get_tensor(k)
                d = os.path.join(
                    spool, "L%03d__%s__%s" % (int(m.group("layer")), m.group("proj"), m.group("suffix").lstrip("."))
                )
                os.makedirs(d, exist_ok=True)
                torch.save(t, os.path.join(d, "e%04d.pt" % int(m.group("eid"))))
                n_exp += 1
        clean = {k: v for k, v in rest.items() if v is not None}
        if clean:
            outp = os.path.join(save_directory, "rest__" + shard)
            _sf_save(clean, outp + ".tmp", metadata={"format": "pt"})
            os.replace(outp + ".tmp", outp)
        done_shards[0] += 1
        if done_shards[0] % 8 == 0:
            lg.info("[REPACK] shards %d/%d  %ds", done_shards[0], len(by_shard), int(time.time() - t0))
        return n_exp

    shards = [s for s in sorted(by_shard) if not s.startswith(("fused__", "rest__"))]
    with ThreadPoolExecutor(max_workers=int(os.environ.get("REPK_THREADS", "6"))) as ex:
        for _ in ex.map(_do_shard, shards):
            pass
    lg.info("[REPACK] single read pass done: %d shards, %ds", len(shards), int(time.time() - t0))

    new_fused = {}
    gnames = sorted(os.listdir(spool))
    lg.info("[REPACK] stacking %d groups...", len(gnames))
    ndone = 0
    for dname in gnames:
        lnum, proj, suf = dname.split("__")
        gdir = os.path.join(spool, dname)
        parts = sorted(os.listdir(gdir))
        if len(parts) < 2:
            shutil.rmtree(gdir, ignore_errors=True)
            continue
        tens = [torch.load(os.path.join(gdir, p), weights_only=True) for p in parts]
        buf = torch.stack(tens)
        del tens
        fk = "model.layers.%d.moe.%s.%s" % (int(lnum[1:]), proj, suf)
        fname = "fused__%s__%s__%s.safetensors" % (lnum, proj, suf)
        _sf_save({fk: buf.contiguous()}, os.path.join(save_directory, fname + ".tmp"), metadata={"format": "pt"})
        os.replace(os.path.join(save_directory, fname + ".tmp"), os.path.join(save_directory, fname))
        del buf
        shutil.rmtree(gdir, ignore_errors=True)
        new_fused[fk] = fname
        ndone += 1
        if ndone % 64 == 0:
            lg.info("[REPACK] groups %d/%d  %ds", ndone, len(gnames), int(time.time() - t0))

    nm = {}
    for k, v in wmap.items():
        m = pat.match(k)
        if m:
            fk = "model.layers.%s.moe.%s%s" % (m.group("layer"), m.group("proj"), m.group("suffix"))
            if fk in new_fused:
                nm[fk] = new_fused[fk]
            continue
        rp = "rest__" + v
        nm[k] = rp if os.path.exists(os.path.join(save_directory, rp)) else v
    index["weight_map"] = nm
    tmp = idx_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(index, f, indent=4, ensure_ascii=False)
    os.replace(tmp, idx_path)

    dp = os.path.join(save_directory, "quant_model_description.json")
    if os.path.exists(dp):
        with open(dp, encoding="utf-8") as f:
            desc = json.load(f)
        body = desc.get("quant_description") if isinstance(desc.get("quant_description"), dict) else desc
        add = {}
        for k in list(body):
            m = pat.match(k)
            if m:
                fk = "model.layers.%s.moe.%s%s" % (m.group("layer"), m.group("proj"), m.group("suffix"))
                add[fk] = body[k]
                del body[k]
        body.update(add)
        tmp = dp + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(desc, f, indent=4, ensure_ascii=False)
        os.replace(tmp, dp)

    referenced = set(nm.values())
    removed = 0
    for fn in os.listdir(save_directory):
        if (
            fn.endswith(".safetensors")
            and not fn.startswith(("fused__", "rest__"))
            and fn not in referenced
            and fn in set(wmap.values())
        ):
            os.remove(os.path.join(save_directory, fn))
            removed += 1
    shutil.rmtree(spool, ignore_errors=True)
    _rename_shards_to_standard(save_directory, idx_path, lg)
    lg.info("[REPACK] DONE fused=%d removed_originals=%d elapsed=%ds", len(new_fused), removed, int(time.time() - t0))
    return len(new_fused)


def _rename_shards_to_standard(save_directory: str, idx_path: str, lg) -> None:
    """Rename repacked shards to the standard ``quant_model_weights-NNNNN-of-NNNNN`` sequence."""
    import re

    with open(idx_path, encoding="utf-8") as f:
        index = json.load(f)
    wmap = index["weight_map"]
    files = sorted(set(wmap.values()) - {"quant_model_weights-mtp.safetensors"})
    if not files:
        return
    total = len(files)
    total_str = "%05d" % total
    pat = re.compile(r"^quant_model_weights-(\d{5})-of-(\d{5})\.safetensors$")
    std_idx = {}
    legacy = []
    for fn in files:
        m = pat.match(fn)
        if m:
            std_idx[fn] = int(m.group(1))
        else:
            legacy.append(fn)
    plan = {}  # old_name -> new_name
    for old_name, idx_num in std_idx.items():
        std_name = "quant_model_weights-%05d-of-%s.safetensors" % (idx_num, total_str)
        if old_name != std_name:
            plan[old_name] = std_name
    next_idx = max(std_idx.values(), default=0) + 1
    for old_name in legacy:
        plan[old_name] = "quant_model_weights-%05d-of-%s.safetensors" % (next_idx, total_str)
        next_idx += 1
    if not plan:
        return
    missing = [f2 for f2 in files if not os.path.exists(os.path.join(save_directory, f2))]
    if missing:
        raise InvalidModelError(
            "index %s references missing shard(s): %s" % (idx_path, missing[:5]),
            action="Regenerate the artifact from a full quantization run.",
        )
    planned = set(plan.values())
    existing_names = set(os.listdir(save_directory))
    collide = planned & (existing_names - set(plan.keys()))
    if collide:
        raise InvalidModelError(
            "rename target %s collides with an existing file in %s" % (sorted(collide)[:3], idx_path),
            action="Remove stale shards and rerun the quantization.",
        )
    done = []  # (new_path, old_path) pairs for rollback
    tmp = idx_path + ".tmp"
    try:
        for key in wmap:
            if wmap[key] in plan:
                wmap[key] = plan[wmap[key]]
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(index, f, indent=4, ensure_ascii=False)
        for old_name, new_name in plan.items():
            new_path = os.path.join(save_directory, new_name)
            if os.path.exists(new_path):
                raise InvalidModelError(
                    "target %s already exists; cannot rename %s" % (new_name, old_name),
                    action="Remove stale shards and rerun the quantization.",
                )
            os.rename(os.path.join(save_directory, old_name), new_path)
            done.append((new_path, os.path.join(save_directory, old_name)))
        os.replace(tmp, idx_path)
    except Exception:
        for new_path, old_path in reversed(done):
            try:
                os.rename(new_path, old_path)
            except OSError:
                lg.error("[REPACK] rollback failed for %s -> %s; artifact may be inconsistent", new_path, old_path)
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass
        raise
    lg.info("[REPACK] renamed %d shards to standard naming (of %d)", len(plan), total)


def _open_shard(path: str, keys):
    """Context manager returning {key: tensor} for ``keys`` in a safetensors shard."""
    from contextlib import contextmanager

    @contextmanager
    def _ctx():
        from safetensors import safe_open

        out = {}
        with safe_open(path, framework="pt") as f:
            ks = set(f.keys())
            for k in keys:
                if k in ks:
                    out[k] = f.get_tensor(k)
        yield out

    return _ctx()


def _export_mtp_and_ssmax(save_directory: str, adapter) -> int:
    """Full-coverage export (hard requirement: no source module may be dropped).

    The layer-wise runner only visits model.layers.0..num_hidden-1, so the MTP
    draft layers (num_hidden..+num_nextn) and the per-sparse-layer ``ssmax_s``
    buffers would otherwise be absent from the artifact. This applies the exact
    same quarot/smooth contract on CPU and writes them as FLOAT:

        right consumers : W' = (W·diag(1+γ_src)) @ Rext
        left  consumers : W' = Rext^T @ W
        eh_proj         : folds enorm(1+γe)|hnorm(1+γh) per half, @ blockdiag(R,R)
        folded norms    : stored 0  (vllm kernel computes 1+w => neutral)
        untouched norms (q_norm/k_norm) and ssmax_s: verbatim copies

    Idempotent: keys already present in the index are skipped, so this is safe
    to run repeatedly and usable as a standalone post-hoc tool (add_mtp.py).
    """
    from safetensors.torch import save_file as _sf_save
    from safetensors import safe_open as _sf_open

    idx_path = os.path.join(save_directory, "quant_model_weights.safetensors.index.json")
    with open(idx_path, encoding="utf-8") as f:
        index = json.load(f)
    wmap = index["weight_map"]
    mtp_ids = adapter._mtp_layer_ids()
    if not mtp_ids and not any(k.endswith("ssmax_s") for k in adapter.loader.weight_map):
        return 0

    opt = os.path.join(save_directory, "optional", "quarot.safetensors")
    # v6.7: the exporter must not assume quarot ran. Without optional/quarot.safetensors
    # there is no rotation to apply: MTP tensors export as RAW bf16 copies (norms included,
    # since nothing was fused and _decenter_zc_norms leaves non-decoder norms untouched, the
    # checkpoint's zero-centered gamma is exactly what the (1+w) kernels expect).
    rotated = os.path.exists(opt)
    R = None
    if rotated:
        with _sf_open(opt, framework="pt") as f:
            R = f.get_tensor("global_rotation").float()
    else:
        get_logger().info("MTP/ssmax export: no optional/quarot.safetensors -> raw float copy mode")

    def src(key):
        return adapter.loader.load_fp8_or_bf16(key).float()

    def blk(d):
        if not rotated:
            return None
        if d == R.shape[0]:
            return R
        n = d // R.shape[0]
        return torch.block_diag(*([R] * n))

    new: Dict[str, torch.Tensor] = {}
    src_idx = adapter.loader.weight_map
    for L in mtp_ids:
        p = f"model.layers.{L}."
        if not rotated:
            for suffix in (
                "self_attn.q_proj",
                "self_attn.k_proj",
                "self_attn.v_proj",
                "self_attn.g_proj",
                "self_attn.o_proj",
                "mlp.gate_proj",
                "mlp.up_proj",
                "mlp.down_proj",
                "eh_proj",
                "transformer.shared_head.output",
                "input_layernorm",
                "post_attention_layernorm",
                "enorm",
                "hnorm",
                "transformer.shared_head.norm",
                "self_attn.q_norm",
                "self_attn.k_norm",
            ):
                new[p + suffix + ".weight"] = src(p + suffix + ".weight").to(torch.bfloat16)
            continue
        gi = 1.0 + src(p + "input_layernorm.weight")
        gp = 1.0 + src(p + "post_attention_layernorm.weight")
        for n in (
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
            "self_attn.g_proj",
            "mlp.gate_proj",
            "mlp.up_proj",
        ):
            k = p + n + ".weight"
            g = gi if n.startswith("self_attn") else gp
            new[k] = ((src(k) * g) @ blk(src(k).shape[1])).to(torch.bfloat16)
        for n in ("self_attn.o_proj", "mlp.down_proj"):
            k = p + n + ".weight"
            new[k] = (blk(src(k).shape[0]).T @ src(k)).to(torch.bfloat16)
        m2 = torch.cat([1.0 + src(p + "enorm.weight"), 1.0 + src(p + "hnorm.weight")])
        # eh_proj WRITES the MTP residual stream (consumed by mtp_block in the
        # rotated basis) while READING two rotated streams -> sandwich:
        #   W' = R^T · (W · diag(cat(1+γe, 1+γh))) · blockdiag(R, R)
        new[p + "eh_proj.weight"] = (blk(R.shape[0]).T @ ((src(p + "eh_proj.weight") * m2) @ blk(2 * R.shape[0]))).to(
            torch.bfloat16
        )
        gsh = 1.0 + src(p + "transformer.shared_head.norm.weight")
        new[p + "transformer.shared_head.output.weight"] = (
            (src(p + "transformer.shared_head.output.weight") * gsh) @ blk(R.shape[0])
        ).to(torch.bfloat16)
        for n in ("input_layernorm", "post_attention_layernorm", "enorm", "hnorm", "transformer.shared_head.norm"):
            new[p + n + ".weight"] = torch.zeros_like(src(p + n + ".weight"))
        for n in ("self_attn.q_norm", "self_attn.k_norm"):
            new[p + n + ".weight"] = src(p + n + ".weight").to(torch.bfloat16)
    for k in src_idx:
        if k.endswith("ssmax_s"):
            new[k] = adapter.loader.get_tensor(k)

    add = {k: v for k, v in new.items() if k not in wmap}
    if not add:
        return 0
    fn = "quant_model_weights-mtp.safetensors"
    _sf_save({k: v.contiguous() for k, v in add.items()}, os.path.join(save_directory, fn), metadata={"format": "pt"})
    for k in add:
        wmap[k] = fn
    total = 0
    for shard in set(wmap.values()):
        pth = os.path.join(save_directory, shard)
        if os.path.exists(pth):
            total += os.path.getsize(pth)
    index.setdefault("metadata", {})["total_size"] = total
    with open(idx_path, "w", encoding="utf-8") as f:
        json.dump(index, f, indent=4, ensure_ascii=False)

    desc_path = os.path.join(save_directory, "quant_model_description.json")
    if os.path.exists(desc_path):
        with open(desc_path, encoding="utf-8") as f:
            desc = json.load(f)
        body = desc.get("quant_description") if isinstance(desc.get("quant_description"), dict) else desc
        for k in add:
            body[k] = "FLOAT"
        with open(desc_path, "w", encoding="utf-8") as f:
            json.dump(desc, f, indent=4, ensure_ascii=False)
    return len(add)


_ZC_NORM_PAT = None


def _decenter_zc_norms(save_directory: str) -> int:
    """Save-time half of the zero-centered RMSNorm correction (see
    `_load_decoder_layer_weights`): every Step5RMSNorm tensor was loaded as
    w_eff = 1 + w_ckpt so that calibration math, LN->Linear folding and smooth
    scales use the TRUE multiplicative factor. vllm-ascend kernels compute
    (1 + w_stored), so the artifact must store w_stored = w_eff - 1:
      * fused norms (input/post/model.norm): w_eff == 1/s  -> stored 1/s - 1
        (a purely quarot-fused neutral norm ends up stored 0 -> kernel gives 1);
      * unfused norms (q_norm/k_norm/indexer q_norm): round-trip to w_ckpt.
    Vision LayerNorms / sparse_indexer_k_norm (LayerNorm semantics) never match.
    Byte-range in-place rewrite: shapes/dtypes/index are untouched.
    """
    import re

    global _ZC_NORM_PAT
    if _ZC_NORM_PAT is None:
        _ZC_NORM_PAT = re.compile(
            r"^(model\.norm|model\.layers\.\d+\.(?:input_layernorm|post_attention_layernorm"
            r"|self_attn\.(?:q_norm|k_norm|sparse_indexer_q_norm)))\.weight$"
        )
    idx_path = os.path.join(save_directory, "quant_model_weights.safetensors.index.json")
    if not os.path.exists(idx_path):
        return 0
    with open(idx_path, encoding="utf-8") as _f:
        wmap = json.load(_f)["weight_map"]
    by_shard = defaultdict(list)
    for k in wmap:
        if _ZC_NORM_PAT.match(k):
            by_shard[wmap[k]].append(k)
    if not by_shard:
        return 0
    dt_map = {"F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16}
    patched = 0
    for shard, keys in by_shard.items():
        path = os.path.join(save_directory, shard)
        if not os.path.exists(path):
            continue
        with open(path, "rb") as f:
            n = int.from_bytes(f.read(8), "little")
            header = json.loads(f.read(n))
        data_start = 8 + n
        new_bytes = []
        with open(path, "rb") as f:
            for k in keys:
                info = header[k]
                dt = dt_map.get(info["dtype"])
                if dt is None:
                    continue
                lo, hi = info["data_offsets"]
                f.seek(data_start + lo)
                t = torch.frombuffer(bytearray(f.read(hi - lo)), dtype=dt)
                v = (t.float() - 1.0).to(dt)
                new_bytes.append(
                    (lo, v.view(torch.uint16).numpy().tobytes() if dt == torch.bfloat16 else v.numpy().tobytes())
                )
        if new_bytes:
            with open(path, "r+b") as f:
                for lo, blob in new_bytes:
                    f.seek(data_start + lo)
                    f.write(blob)
                f.flush()
            patched += len(new_bytes)
    return patched


def _log_exc(msg):
    """msmodelslim's logger wrapper does not accept .exception()/exc_info (crashes with
    TypeError). Log the traceback via error() text instead.
    """
    import traceback as _tb

    try:
        get_logger().error("%s | trace: %s", msg, _tb.format_exc().strip().replace("\n", " <- "))
    except Exception:  # nosec B110 - logging must never raise from an error handler
        pass


_dump_dir_cache = None
_dump_counts = {}


@logger_setter("msmodelslim.model.step5_preview")
def _swap_zc_norms(root: nn.Module) -> None:
    """Review #1321: after loading weights as (1 + gamma), replace every
    Step5RMSNorm instance with a standard RMSNorm holding the EFFECTIVE weight
    (class-name-conditional, no per-field enumeration). Pure-model.py paths
    keep Step5RMSNorm with the raw centred checkpoint weight, and its
    zero-centered forward applies (1 + w) there: both paths are equivalent.
    """
    for name, mod in list(root.named_modules()):
        if name and mod.__class__.__name__ == "Step5RMSNorm":
            eff = _EffectiveRMSNorm(mod.weight.data, mod.variance_epsilon)
            parent = root.get_submodule(name.rsplit(".", 1)[0]) if "." in name else root
            parent.set_submodule(name.rpartition(".")[2], eff)


class Step5VLModelAdapter(
    BaseModelAdapter,
    ModelInfoInterface,
    ModelSlimPipelineInterfaceV1,
    FlexSmoothQuantInterface,
    IterSmoothInterface,
    AscendV1SaveInterface,
    LayerWiseOffloadOptionalInterface,
):
    # pylint: disable=too-many-ancestors  # interface-hub composition, same as deepseek_v3 adapter
    def __init__(self, model_type: str, model_path: Path, trust_remote_code: bool = False):
        super().__init__(model_type, model_path, trust_remote_code)
        cfg = json.loads((Path(model_path) / "config.json").read_text(encoding="utf-8"))
        self.vl_config = Step5VLConfig(cfg)
        self.full_config = self.vl_config.text_config
        self.loader = Step5WeightLoader(Path(model_path))
        self._tokenizer = None

    # ------------------------------------------------------------------ #
    # ModelInfoInterface
    # ------------------------------------------------------------------ #
    def get_model_pedigree(self) -> str:
        return "step_5_preview"

    def get_model_type(self) -> str:
        return self.model_type

    def get_global_model_torch_dtype(self) -> torch.dtype:
        return torch.bfloat16

    def get_layer_wise_offload_device(self):
        """Offload processed layers to meta so host memory stays bounded
        (offloading to cpu accumulates ~13GB/layer and gets OOM-killed).
        """
        return "meta"

    def _expert_range(self):
        """EP local expert slice [start, end) for the routed experts (per-rank)."""
        return resolve_expert_ep_range(self.full_config.moe_num_experts)[2:]

    # ------------------------------------------------------------------ #
    # model construction / weight loading
    # ------------------------------------------------------------------ #
    def _new_model(self, num_layers: int, device=None) -> Step5ForConditionalGeneration:
        import copy

        vc = copy.copy(self.vl_config)
        vc.text_config = self.full_config.shallow_with_layers(num_layers)
        with patch.object(nn.Linear, "reset_parameters", lambda _self: None):
            model = Step5ForConditionalGeneration(vc, device=device)
        if device is not None:
            model = model.to(device)
        model.requires_grad_(False)
        model.eval()
        return model

    def _load_shared_weights(self, model: Step5ForConditionalGeneration):
        with torch.no_grad():
            model.model.embed_tokens.weight.copy_(self.loader.get_tensor("model.embed_tokens.weight"))
            model.model.norm.weight.copy_(self.loader.get_tensor("model.norm.weight"))
            model.model.norm.weight.add_(1.0)  # zero-centered, see decoder LN note
            model.lm_head.weight.copy_(self.loader.get_tensor("lm_head.weight"))
        _swap_zc_norms(model)

    def _load_vision_weights(self, model: Step5ForConditionalGeneration):
        """Build and load the vision tower (unquantized bf16) so the quantized
        export keeps vision_model.* weights (not quantized, but present).
        """
        model.build_vision()
        with torch.no_grad():
            for name, p in model.vision_model.named_parameters():
                full = f"vision_model.{name}"
                try:
                    p.copy_(self.loader.get_tensor(full))
                except KeyError:
                    raise KeyError(f"vision weight missing in checkpoint: {full}")
            for name, p in model.vit_large_projector.named_parameters():
                full = f"vit_large_projector.{name}"
                try:
                    p.copy_(self.loader.get_tensor(full))
                except KeyError:
                    raise KeyError(f"projector weight missing in checkpoint: {full}")

    def _load_decoder_layer_weights(self, layer: Step5DecoderLayer, prefix: str):
        cfg = self.full_config
        lr = self.loader
        with torch.no_grad():
            # ZERO-CENTERED RMSNorm correction (vendor inference/model.py:955:
            # "x/rms(x)*(1+w), checkpoint weights are centred on zero").
            # Every Step5RMSNorm weight is loaded as (1 + w_ckpt) so the in-memory
            # forward, calibration statistics, LN->Linear gamma folding and smooth
            # scales all operate on the TRUE multiplicative factor. At save time
            # `_decenter_zc_norms` maps stored tensors back to (w_eff - 1), which is
            # exactly what vllm-ascend's (1 + w) kernels expect (fused norms end up
            # stored as 0 -> neutral; untouched norms round-trip to their original).
            layer.input_layernorm.weight.copy_(lr.get_tensor(f"{prefix}.input_layernorm.weight"))
            layer.input_layernorm.weight.add_(1.0)
            layer.post_attention_layernorm.weight.copy_(lr.get_tensor(f"{prefix}.post_attention_layernorm.weight"))
            layer.post_attention_layernorm.weight.add_(1.0)
            attn = layer.self_attn
            attn.q_proj.weight.copy_(lr.get_tensor(f"{prefix}.self_attn.q_proj.weight"))
            attn.k_proj.weight.copy_(lr.get_tensor(f"{prefix}.self_attn.k_proj.weight"))
            attn.v_proj.weight.copy_(lr.get_tensor(f"{prefix}.self_attn.v_proj.weight"))
            attn.o_proj.weight.copy_(lr.get_tensor(f"{prefix}.self_attn.o_proj.weight"))
            if attn.g_proj is not None:
                attn.g_proj.weight.copy_(lr.get_tensor(f"{prefix}.self_attn.g_proj.weight"))
            attn.q_norm.weight.copy_(lr.get_tensor(f"{prefix}.self_attn.q_norm.weight"))
            attn.q_norm.weight.add_(1.0)
            attn.k_norm.weight.copy_(lr.get_tensor(f"{prefix}.self_attn.k_norm.weight"))
            attn.k_norm.weight.add_(1.0)
            if getattr(attn, "_is_sparse", False):
                sa = f"{prefix}.self_attn"
                attn.sparse_indexer_q.weight.copy_(
                    lr.get_tensor(f"{sa}.sparse_indexer_q.weight").to(attn.sparse_indexer_q.weight.dtype)
                )
                attn.sparse_indexer_k.weight.copy_(
                    lr.get_tensor(f"{sa}.sparse_indexer_k.weight").to(attn.sparse_indexer_k.weight.dtype)
                )
                attn.sparse_indexer_z.weight.copy_(
                    lr.get_tensor(f"{sa}.sparse_indexer_z.weight").to(attn.sparse_indexer_z.weight.dtype)
                )
                attn.sparse_indexer_w.weight.copy_(
                    lr.get_tensor(f"{sa}.sparse_indexer_w.weight").to(attn.sparse_indexer_w.weight.dtype)
                )
                attn.sparse_indexer_q_norm.weight.copy_(lr.get_tensor(f"{sa}.sparse_indexer_q_norm.weight"))
                attn.sparse_indexer_q_norm.weight.add_(1.0)
                attn.sparse_indexer_k_norm.weight.copy_(lr.get_tensor(f"{sa}.sparse_indexer_k_norm.weight"))
                attn.sparse_indexer_k_norm.bias.copy_(lr.get_tensor(f"{sa}.sparse_indexer_k_norm.bias"))
            if layer.moe is not None:
                moe = layer.moe
                dev = moe.gate.weight.device
                moe.gate.weight.copy_(lr.get_tensor(f"{prefix}.moe.gate.weight").to(dev))
                moe.router_bias.copy_(lr.get_tensor(f"{prefix}.moe.router_bias").to(dev).float())
                # EP: load only the local expert slice; non-local slots stay None
                for proj in ("gate_proj", "up_proj", "down_proj"):
                    out_f, in_f = (
                        (cfg.moe_intermediate_size, cfg.hidden_size)
                        if proj != "down_proj"
                        else (cfg.hidden_size, cfg.moe_intermediate_size)
                    )
                    for start, end, deq in lr.stacked_expert_chunks(prefix, proj, moe.n_experts, out_f, in_f, dev):
                        for gi in range(start, end):
                            if moe.expert_start <= gi < moe.expert_end:
                                getattr(moe.experts[gi], proj).weight.copy_(deq[gi - start])
                get_logger().info(
                    "[EP_CHECK] rank=%s ep_rank=%s ep_size=%s layer=%s total_experts=%s "
                    "local_experts=%s expert_range=[%s,%s) non_local_experts=%s",
                    dist.get_rank() if dist.is_initialized() else 0,
                    moe.ep_rank,
                    moe.ep_size,
                    layer.layer_idx,
                    moe.n_experts,
                    moe.expert_end - moe.expert_start,
                    moe.expert_start,
                    moe.expert_end,
                    moe.n_experts - (moe.expert_end - moe.expert_start),
                )
                sh = layer.share_expert
                sh.gate_proj.weight.copy_(lr.get_tensor(f"{prefix}.share_expert.gate_proj.weight"))
                sh.up_proj.weight.copy_(lr.get_tensor(f"{prefix}.share_expert.up_proj.weight"))
                sh.down_proj.weight.copy_(lr.get_tensor(f"{prefix}.share_expert.down_proj.weight"))
            else:
                mlp = layer.mlp
                mlp.gate_proj.weight.copy_(lr.get_tensor(f"{prefix}.mlp.gate_proj.weight"))
                mlp.up_proj.weight.copy_(lr.get_tensor(f"{prefix}.mlp.up_proj.weight"))
                mlp.down_proj.weight.copy_(lr.get_tensor(f"{prefix}.mlp.down_proj.weight"))
        _swap_zc_norms(layer)
        layer.self_attn.build_rope(4096, layer.self_attn.q_proj.weight.device)

    def _load_decoder_if_not_exist(self, model: Step5ForConditionalGeneration, idx: int) -> Step5DecoderLayer:
        # `_new_model(1)` pre-creates layer 0 as a zero-filled skeleton, so
        # existence alone does NOT mean "weights loaded" - track loaded indices,
        # otherwise layer 0 exports as zeros (garbage logits).
        # pylint: disable=attribute-defined-outside-init
        loaded = getattr(self, "_loaded_layers", None)
        if loaded is None:
            loaded = self._loaded_layers = set()
        existing = None
        try:
            existing = model.get_submodule(f"model.layers.{idx}")
        except (AttributeError, IndexError):
            existing = None
        if existing is not None and idx in loaded:
            return existing
        dev = next(model.parameters()).device
        with torch.no_grad(), patch.object(nn.Linear, "reset_parameters", lambda _self: None):
            if existing is None:
                get_logger().info("Creating decoder layer %s", idx)
                layer = Step5DecoderLayer(self.full_config, idx, device=dev)
                layer = layer.to(dev)
                layer.requires_grad_(False)
                model.model.layers.append(layer)
            else:
                layer = existing
            self._load_decoder_layer_weights(layer, f"model.layers.{idx}")
            layer.eval()
        loaded.add(idx)
        return layer

    def generate_decoder_layer(
        self, model: Step5ForConditionalGeneration
    ) -> Generator[Tuple[str, nn.Module], None, None]:
        for idx in range(self.full_config.num_hidden_layers):
            layer = self._load_decoder_if_not_exist(model, idx)
            yield f"model.layers.{idx}", layer

    def _iter_quant_modules(self, model: Step5ForConditionalGeneration) -> Generator[Tuple[str, nn.Module], None, None]:
        """Yield decoder layers then vision modules so the config's
        ``linear_quant`` include/exclude patterns can opt vision in or out of
        quantization (data-free visit pipeline). The vision tower is always
        present in the model (and therefore saved), quantized or bf16.
        """
        yield from self.generate_decoder_layer(model)
        if model.vision_model is not None:
            yield "vision_model.conv1", model.vision_model.conv1
            for i, blk in enumerate(model.vision_model.transformer.resblocks):
                yield f"vision_model.transformer.resblocks.{i}", blk
            yield "vision_model.vit_downsampler1", model.vision_model.vit_downsampler1
            yield "vision_model.vit_downsampler2", model.vision_model.vit_downsampler2
            yield "vit_large_projector", model.vit_large_projector

    # ------------------------------------------------------------------ #
    # ModelSlimPipelineInterfaceV1
    # ------------------------------------------------------------------ #
    def handle_dataset(self, dataset: Any, device: DeviceType = DeviceType.NPU) -> List[Any]:
        if self._tokenizer is None:
            self._tokenizer = AutoTokenizer.from_pretrained(str(self.model_path))  # nosec B615: local ckpt dir
        dev = device.value if hasattr(device, "value") else device
        processed = []
        for item in dataset or []:
            text = None
            if isinstance(item, str):
                text = item
            elif isinstance(item, dict):
                text = item.get("inputs_pretokenized") or item.get("text") or item.get("prompt") or item.get("messages")
            else:
                text = (
                    getattr(item, "text", None)
                    or getattr(item, "inputs_pretokenized", None)
                    or getattr(item, "prompt", None)
                )
            if isinstance(text, str) and text.strip():
                ids = self._tokenizer(
                    text,
                    return_tensors="pt",
                    padding=False,
                    truncation=True,
                    max_length=int(os.environ.get("STEP5_CALIB_MAXLEN", "2048")),
                )["input_ids"]
                processed.append({"input_ids": ids.to(dev)})
        if not processed:
            from msmodelslim.utils.exception import InvalidDatasetError

            raise InvalidDatasetError(
                f"handle_dataset produced no calibration samples from {len(dataset or [])} dataset items",
                action="Check calibration dataset text fields (text/inputs_pretokenized/prompt) and tokenizer.",
            )
        return processed

    def handle_dataset_by_batch(self, dataset: Any, batch_size: int, device: DeviceType = DeviceType.NPU) -> List[Any]:
        return self.handle_dataset(dataset, device)

    def init_model(self, device: DeviceType = DeviceType.NPU) -> nn.Module:
        torch.set_default_dtype(torch.bfloat16)
        dev = device.value if hasattr(device, "value") else device
        model = self._new_model(1, device=dev)
        self._load_shared_weights(model)
        self._load_vision_weights(model)
        self._load_decoder_if_not_exist(model, 0)
        model.build_rope(dev, 4096)
        model.eval()
        return model

    def generate_model_visit(self, model: nn.Module) -> Generator[ProcessRequest, Any, None]:
        return generated_decoder_layer_visit_func(model, transformer_blocks=self._iter_quant_modules(model))

    def generate_model_forward(self, model: nn.Module, inputs: Any) -> Generator[ProcessRequest, Any, None]:
        first_block_input = None

        def break_hook(module, hook_args, hook_kwargs):
            nonlocal first_block_input
            first_block_input = (hook_args, hook_kwargs)
            raise TransformersForwardBreak()

        block = model.model.layers[0]
        handler = block.register_forward_pre_hook(break_hook, with_kwargs=True, prepend=True)
        try:
            if isinstance(inputs, dict):
                model(**inputs)
            elif isinstance(inputs, (list, tuple)):
                model(*inputs)
            else:
                model(inputs)
        except TransformersForwardBreak:
            pass
        finally:
            handler.remove()

        if first_block_input is None:
            raise InvalidModelError("Can't get first block input.", action="Check model and inputs")
        args, kwargs = first_block_input

        for name, block in self.generate_decoder_layer(model):
            outputs = yield ProcessRequest(name, block, args, kwargs)
            hidden = outputs[0] if isinstance(outputs, (tuple, list)) else outputs
            args = (hidden, args[1])

    def enable_kv_cache(self, model: nn.Module, need_kv_cache: bool) -> None:
        pass

    # ------------------------------------------------------------------ #
    # shared-stream consumers
    # ------------------------------------------------------------------ #
    def _mtp_layer_ids(self) -> List[int]:
        n = int(getattr(self.full_config, "num_hidden_layers", 0))
        k = int(getattr(self.full_config, "num_nextn_predict_layers", 0))
        return list(range(n, n + k))

    def _indexer_targets(self, layer_idx: int) -> List[str]:
        """sparse_indexer_{q,k,z,w} 与 q/k/v/g 消费同一条 input_layernorm 后的
        hidden 流（serve 端 Step5FusedQKVIndexerLinear 融进同一 GEMM）。
        旋转 / γ 折叠 / 平滑三处映射必须一并覆盖，否则 indexer 分支基差不匹配。
        仅稀疏层存在这些模块（model.py:217 _is_sparse）。
        """
        if not self.full_config.is_sparse_layer(layer_idx):
            return []
        sa = f"model.layers.{layer_idx}.self_attn."
        return [sa + f"sparse_indexer_{x}" for x in ("q", "k", "z", "w")]

    # ------------------------------------------------------------------ #
    # smooth (IterSmooth / FlexSmooth)
    # ------------------------------------------------------------------ #
    def get_adapter_config_for_subgraph(self) -> List[AdapterConfig]:
        adapter_config = []
        for layer_idx in range(self.full_config.num_hidden_layers):
            adapter_config.append(
                AdapterConfig(
                    subgraph_type="norm-linear",
                    mapping=MappingConfig(
                        source=f"model.layers.{layer_idx}.input_layernorm",
                        targets=(
                            [
                                f"model.layers.{layer_idx}.self_attn.q_proj",
                                f"model.layers.{layer_idx}.self_attn.k_proj",
                                f"model.layers.{layer_idx}.self_attn.v_proj",
                                f"model.layers.{layer_idx}.self_attn.g_proj",
                            ]
                            + self._indexer_targets(layer_idx)
                        ),
                    ),
                )
            )
            if self.full_config.is_moe_layer(layer_idx):
                targets = [
                    f"model.layers.{layer_idx}.moe.gate",
                    f"model.layers.{layer_idx}.share_expert.gate_proj",
                    f"model.layers.{layer_idx}.share_expert.up_proj",
                ]
                # Local expert window: single-process runs get the full
                # [0, n_experts) range; multi-card layer-wise runs get
                # this EP shard automatically (dist world_size > 1).
                # Out-of-window slots are None and must not be named here.
                lo, hi = self._expert_range()
                for i in range(lo, hi):
                    targets += [
                        f"model.layers.{layer_idx}.moe.experts.{i}.gate_proj",
                        f"model.layers.{layer_idx}.moe.experts.{i}.up_proj",
                    ]
                adapter_config.append(
                    AdapterConfig(
                        subgraph_type="norm-linear",
                        mapping=MappingConfig(
                            source=f"model.layers.{layer_idx}.post_attention_layernorm", targets=targets
                        ),
                    )
                )
            else:
                adapter_config.append(
                    AdapterConfig(
                        subgraph_type="norm-linear",
                        mapping=MappingConfig(
                            source=f"model.layers.{layer_idx}.post_attention_layernorm",
                            targets=[
                                f"model.layers.{layer_idx}.mlp.gate_proj",
                                f"model.layers.{layer_idx}.mlp.up_proj",
                            ],
                        ),
                    )
                )
        return adapter_config

    def get_bake_names(self) -> Tuple[List[str], List[str]]:
        return [], []

    # ------------------------------------------------------------------ #
    # AscendV1 save: emit packed-3-D experts so `msmodelslim quant` output
    # is directly loadable by vllm(-ascend) Step5 without extra scripts
    # ------------------------------------------------------------------ #
    def ascendv1_save_postprocess(self, model: nn.Module, save_directory: str) -> None:
        if dist.is_available() and dist.is_initialized() and dist.get_rank() != 0:
            return
        try:
            n = _repack_step5_experts_packed(save_directory)
            if n:
                get_logger().info("step5 ascendv1_save_postprocess: fused %d packed-3D expert tensors", n)
        except Exception:  # noqa: BLE000 - never fail the quant run on repack
            _log_exc("step5 ascendv1_save_postprocess: expert repack failed; artifact stays per-expert 2D")
        try:
            n2 = _decenter_zc_norms(save_directory)
            if n2:
                get_logger().info(
                    "step5 ascendv1_save_postprocess: decentered %d zero-centered "
                    "norm tensors (vllm (1+w) kernel contract)",
                    n2,
                )
        except Exception:  # noqa: BLE000
            _log_exc("step5 ascendv1_save_postprocess: norm decenter failed; norms stored as w_eff")
        try:
            n3 = _export_mtp_and_ssmax(save_directory, self)
            if n3:
                get_logger().info(
                    "step5 ascendv1_save_postprocess: exported %d MTP/ssmax tensors (full-coverage, quarot-correct)", n3
                )
        except Exception:  # noqa: BLE000
            _log_exc("step5 ascendv1_save_postprocess: MTP export failed; artifact lacks mtp layers")
        # Coverage audit: every source checkpoint key must be represented in the
        # artifact (allowing only the fp8 *_scale_inv -> mxfp4 weight_scale
        # substitution for quantized modules). Missing keys are logged loudly;
        # silent module loss is forbidden.
        try:
            with open(
                os.path.join(save_directory, "quant_model_weights.safetensors.index.json"), encoding="utf-8"
            ) as f:
                wm_disk = json.load(f)["weight_map"]
                art = set(wm_disk)
                missing_files = sorted(
                    {v for v in wm_disk.values() if not os.path.exists(os.path.join(save_directory, v))}
                )
            missing = []
            for k in self.loader.weight_map:
                if k in art:
                    continue
                if k.endswith("_scale_inv") and (
                    k[: -len("_scale_inv")] in art or (k[: -len("_scale_inv")] + "_scale") in art
                ):
                    continue  # fp8 scale replaced by mxfp4 scale system
                missing.append(k)
            if missing:
                get_logger().warning(
                    "step5 coverage audit: %d source keys MISSING from artifact, e.g. %s", len(missing), missing[:5]
                )
            elif missing_files:
                get_logger().warning(
                    "step5 coverage audit: %d referenced shard file(s) MISSING from %s, e.g. %s",
                    len(missing_files),
                    save_directory,
                    missing_files[:5],
                )
            else:
                get_logger().info(
                    "step5 coverage audit: PASS (%d source keys all represented)", len(self.loader.weight_map)
                )
        except Exception:  # noqa: BLE000
            _log_exc("step5 coverage audit failed to run")
