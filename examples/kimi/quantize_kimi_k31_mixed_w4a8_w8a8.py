#!/usr/bin/env python3
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Zero-staging streaming mixed-precision quantizer for Kimi-K3.1-Pro:
  - Routed experts (w1/w2/w3): SiTU-aware flex_awq_ssz (w3->w2) + step=10 SSZ INT4 (/16.0)
  - 14 non-expert dense projections: flex_smooth_quant + per-channel W8A8 INT8 ([N, 1] f32)
  - 24 DSA layers: skip input_layernorm & q_a_layernorm SmoothQuant; keep all 120
    self_attn.indexer.* tensors and all 92 gate.e_score_correction_bias bit-exact.
  - Zero .bf16_staging: writes deterministic 339 shards (<= 4 GiB) directly.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import struct
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.multiprocessing as mp
from safetensors import safe_open
from safetensors.torch import save_file as st_save_file

DSA_LAYERS = {
    3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47,
    51, 55, 59, 63, 67, 71, 75, 79, 83, 87, 91, 92,
}

W8A8_PROJ_PATTERNS = (
    ".self_attn.q_proj.",
    ".self_attn.k_proj.",
    ".self_attn.v_proj.",
    ".self_attn.q_a_proj.",
    ".self_attn.q_b_proj.",
    ".self_attn.kv_a_proj_with_mqa.",
    "layers.0.mlp.gate_proj.",
    "layers.0.mlp.up_proj.",
    "layers.0.mlp.down_proj.",
    ".block_sparse_moe.routed_expert_up_proj.",
    ".block_sparse_moe.routed_expert_down_proj.",
    ".block_sparse_moe.shared_experts.up_proj.",
    ".block_sparse_moe.shared_experts.down_proj.",
    ".block_sparse_moe.shared_experts.gate_proj.",
)

_E2M1_FLOAT = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
     -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)

_LAYER_RE = re.compile(r"\.layers\.(\d+)\.")
_EXPERT_PACKED_RE = re.compile(
    r".*block_sparse_moe\.experts\.(\d+)\.(w1|w2|w3)\.weight_packed$"
)
_EXPERT_SCALE_RE = re.compile(
    r".*block_sparse_moe\.experts\.(\d+)\.(w1|w2|w3)\.weight_scale$"
)


def parse_layer_id(name: str) -> Optional[int]:
    m = _LAYER_RE.search(name)
    return int(m.group(1)) if m else None


def is_w8a8_weight(name: str) -> bool:
    if not name.endswith(".weight"):
        return False
    return any(pat in name for pat in W8A8_PROJ_PATTERNS)


def read_safetensors_header(file_path: Path) -> dict:
    with open(file_path, "rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(header_len).decode("utf-8"))


def dtype_nbytes(st_dtype: str) -> int:
    return {
        "F32": 4, "I32": 4, "BF16": 2, "F16": 2,
        "I8": 1, "U8": 1, "I64": 8, "F64": 8,
    }[st_dtype]


def dequantize_mxfp4_gpu(packed: torch.Tensor, scale: torch.Tensor, lut: torch.Tensor) -> torch.Tensor:
    n, k_half = packed.shape
    pf = packed.to(torch.int32).flatten()
    idx = torch.stack([pf & 0x0F, (pf >> 4) & 0x0F], dim=1).flatten()
    vals = lut[idx].reshape(n, k_half * 2)
    sc = torch.exp2((scale.to(torch.int32) - 127).float()).repeat_interleave(32, dim=1)
    return vals * sc


def quant_int8_per_token_sym(x: torch.Tensor) -> torch.Tensor:
    absmax = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    s = absmax / 127.0
    return torch.round(x / s).clamp(-127, 127) * s


def quant_int8_per_channel_sym_fake(w: torch.Tensor) -> torch.Tensor:
    absmax = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
    s = absmax / 127.0
    return torch.round(w / s).clamp(-127, 127) * s


def quant_int8_per_channel_real(w: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    wf = w.float()
    absmax = wf.abs().amax(dim=1, keepdim=True).clamp(min=1e-12)
    scale = (absmax / 127.0).to(torch.float32)
    q = torch.round(wf / scale).clamp(-127, 127).to(torch.int8)
    if not torch.isfinite(scale).all() or not (scale > 0).all():
        raise RuntimeError("Invalid INT8 scale detected")
    return q.contiguous(), scale.contiguous()


def ssz_int4_quantize_per_row(w: torch.Tensor, step: int = 10) -> Tuple[torch.Tensor, torch.Tensor]:
    """Vectorized per-row SSZ (step=10) INT4 quantization matching Hygon slimquant_w4a8 (/16.0)."""
    wf = w.float()
    n, k = wf.shape
    if k % 2 != 0:
        raise ValueError(f"INT4 packing requires even K, got {k}")
    absmax = wf.abs().amax(dim=1, keepdim=True).clamp(min=1e-12)
    ratios = torch.linspace(0.5 + 0.5 / step, 1.0, step, device=wf.device, dtype=torch.float32).view(step, 1, 1)
    clips = absmax.unsqueeze(0) * ratios  # [step, N, 1]
    step_szs = clips / 7.0
    q_all = torch.round((wf.unsqueeze(0) / step_szs).clamp(-8.0, 7.0)).clamp(-8.0, 7.0)  # [step, N, K]
    mse = (q_all * step_szs - wf.unsqueeze(0)).pow(2).mean(dim=2)  # [step, N]
    best_idx = mse.argmin(dim=0)  # [N]
    row_idx = torch.arange(n, device=wf.device)
    best_q = q_all[best_idx, row_idx].to(torch.int8)
    best_clip = clips[best_idx, row_idx]

    unsigned = best_q.to(torch.uint8)
    packed = ((unsigned[..., ::2] << 4) | (unsigned[..., 1::2] & 0x0F)).to(torch.int8)
    scale_f32 = ((best_clip / 7.0) / 16.0).to(torch.float32)
    if not torch.isfinite(scale_f32).all() or not (scale_f32 > 0).all():
        raise RuntimeError("Invalid INT4 SSZ scale detected")
    return packed.contiguous(), scale_f32.contiguous()


def ssz_fake_int4_per_row(w: torch.Tensor, step: int = 10) -> torch.Tensor:
    wf = w.float()
    n, _ = wf.shape
    absmax = wf.abs().amax(dim=1, keepdim=True).clamp(min=1e-12)
    ratios = torch.linspace(0.5 + 0.5 / step, 1.0, step, device=wf.device, dtype=torch.float32).view(step, 1, 1)
    clips = absmax.unsqueeze(0) * ratios  # [step, N, 1]
    step_szs = clips / 7.0
    rec_all = torch.round((wf.unsqueeze(0) / step_szs).clamp(-8.0, 7.0)).clamp(-8.0, 7.0) * step_szs
    mse = (rec_all - wf.unsqueeze(0)).pow(2).mean(dim=2)  # [step, N]
    best_idx = mse.argmin(dim=0)
    return rec_all[best_idx, torch.arange(n, device=wf.device)]


def situ_mul(gate: torch.Tensor, up: torch.Tensor, beta: float = 4.0, linear_beta: float = 25.0) -> torch.Tensor:
    g = beta * torch.tanh(gate / beta) * torch.sigmoid(gate)
    u = linear_beta * torch.tanh(up / linear_beta)
    return g * u


def make_smooth_scale(a_max: torch.Tensor, w_max: torch.Tensor, alpha: float, beta: float, clamp_min: float = 0.1, clamp_max: float = 10.0) -> torch.Tensor:
    a = a_max.float().clamp(min=1e-5)
    w = w_max.float().clamp(min=1e-5)
    s = (a.pow(alpha) / w.pow(beta)).clamp(min=clamp_min, max=clamp_max)
    return s


@torch.no_grad()
def search_smooth_scale(
    x_norm: torch.Tensor,
    quant_weights: List[torch.Tensor],
    all_consumer_weights: List[torch.Tensor],
) -> torch.Tensor:
    """Search (alpha, beta) on norm->linear subgraph using post-RMSNorm activations X_norm."""
    a = x_norm.float()
    if a.shape[0] > 1024:
        a = a[:1024]
    a_max = a.abs().amax(dim=0)
    w_cat = torch.cat([w.float() for w in all_consumer_weights], dim=0)
    w_max = w_cat.abs().amax(dim=0)

    fps = [a @ w.float().T for w in quant_weights]
    norms = [fp.pow(2).mean().sqrt().clamp(min=1e-8) for fp in fps]

    best_err = float("inf")
    best_s = torch.ones_like(a_max)

    # First evaluate s=1 baseline
    base_err = 0.0
    for w, fp, nrm in zip(quant_weights, fps, norms):
        qout = quant_int8_per_token_sym(a) @ quant_int8_per_channel_sym_fake(w.float()).T
        base_err += ((qout - fp).pow(2).mean().sqrt() / nrm).item()
    best_err = base_err

    candidates = []
    for alpha in np.round(np.arange(0.1, 1.0, 0.1), 2):
        candidates.append((float(alpha), float(round(1.0 - alpha, 2))))
    for alpha in np.round(np.arange(0.3, 0.9, 0.1), 2):
        for beta in np.round(np.arange(0.1, 0.7, 0.1), 2):
            candidates.append((float(alpha), float(beta)))

    for alpha, beta in candidates:
        s = make_smooth_scale(a_max, w_max, alpha, beta)
        sa = quant_int8_per_token_sym(a / s)
        err = 0.0
        for w, fp, nrm in zip(quant_weights, fps, norms):
            sw = quant_int8_per_channel_sym_fake(w.float() * s.unsqueeze(0))
            err += ((sa @ sw.T - fp).pow(2).mean().sqrt() / nrm).item()
        if err < best_err:
            best_err = err
            best_s = s
    return best_s


@torch.no_grad()
def search_awq_ssz_situ(
    z_act: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w3: torch.Tensor,
    ssz_step: int = 10,
) -> torch.Tensor:
    """SiTU-aware flex_awq_ssz scale search for experts.*.w3 -> experts.*.w2."""
    z = z_act.float()
    if z.shape[0] > 512:
        z = z[:512]
    g = z @ w1.T
    u0 = z @ w3.T
    a0 = situ_mul(g, u0)
    fp_out = a0 @ w2.T
    normal = fp_out.pow(2).mean().sqrt().clamp(min=1e-8)

    a_max = a0.abs().amax(dim=0)
    w2_max = w2.abs().amax(dim=0)

    # Baseline alpha=0 (s=1.0)
    w2_q0 = ssz_fake_int4_per_row(w2, step=5)
    best_err = ((quant_int8_per_token_sym(a0) @ w2_q0.T - fp_out).pow(2).mean().sqrt() / normal).item()
    best_s = torch.ones_like(a_max)

    for alpha in (0.2, 0.4, 0.6, 0.8, 1.0):
        s = make_smooth_scale(a_max, w2_max, alpha, 0.0, clamp_min=0.2, clamp_max=5.0)
        u_scaled = z @ (w3 / s.unsqueeze(1)).T
        a_scaled = situ_mul(g, u_scaled)
        w2_q = ssz_fake_int4_per_row(w2 * s.unsqueeze(0), step=5)
        q_out = quant_int8_per_token_sym(a_scaled) @ w2_q.T
        err = ((q_out - fp_out).pow(2).mean().sqrt() / normal).item()
        if err < best_err:
            best_err = err
            best_s = s
    return best_s


# ============================================================
# Static 339-shard planner
# ============================================================

def build_expected_tensors(input_path: Path, num_layers_limit: Optional[int] = None) -> List[dict]:
    index_data = json.loads((input_path / "model.safetensors.index.json").read_text(encoding="utf-8"))
    weight_map: Dict[str, str] = index_data["weight_map"]

    # Group keys by source shard in canonical file order
    shard_headers: Dict[str, dict] = {}
    shards_ordered = sorted(set(weight_map.values()))
    seen_keys = []
    for sf in shards_ordered:
        hdr = read_safetensors_header(input_path / sf)
        shard_headers[sf] = hdr
        for k in hdr:
            if k == "__metadata__":
                continue
            lid = parse_layer_id(k)
            if num_layers_limit is not None and lid is not None and lid >= num_layers_limit:
                continue
            seen_keys.append((k, sf, hdr[k]))

    expected = []
    for k, sf, meta in seen_keys:
        shape = list(meta["shape"])
        st_dtype = meta["dtype"]
        lid = parse_layer_id(k)

        if _EXPERT_PACKED_RE.match(k):
            out_name = k.replace("weight_packed", "weight")
            expected.append({
                "name": out_name, "src_name": k, "src_file": sf,
                "layer_id": lid, "kind": "expert_weight",
                "dtype": "I8", "shape": shape, "nbytes": int(np.prod(shape)) * 1,
            })
        elif _EXPERT_SCALE_RE.match(k):
            out_shape = [shape[0], 1]
            expected.append({
                "name": k, "src_name": k, "src_file": sf,
                "layer_id": lid, "kind": "expert_scale",
                "dtype": "F32", "shape": out_shape, "nbytes": int(np.prod(out_shape)) * 4,
            })
        elif is_w8a8_weight(k):
            expected.append({
                "name": k, "src_name": k, "src_file": sf,
                "layer_id": lid, "kind": "w8a8_weight",
                "dtype": "I8", "shape": shape, "nbytes": int(np.prod(shape)) * 1,
            })
            sc_name = k[:-len(".weight")] + ".weight_scale"
            sc_shape = [shape[0], 1]
            expected.append({
                "name": sc_name, "src_name": k, "src_file": sf,
                "layer_id": lid, "kind": "w8a8_scale",
                "dtype": "F32", "shape": sc_shape, "nbytes": int(np.prod(sc_shape)) * 4,
            })
        else:
            expected.append({
                "name": k, "src_name": k, "src_file": sf,
                "layer_id": lid, "kind": "passthrough",
                "dtype": st_dtype, "shape": shape, "nbytes": int(np.prod(shape)) * dtype_nbytes(st_dtype),
            })
    return expected


def pack_shards(expected: List[dict], target_shards: Optional[int] = 339, max_file_bytes: int = 4 * 1024**3) -> List[List[dict]]:
    def _pack_with_limit(limit: int) -> List[List[dict]]:
        shards: List[List[dict]] = []
        cur: List[dict] = []
        cur_bytes = 0
        for item in expected:
            nb = item["nbytes"]
            # Reserve 512 KB margin for JSON header + 8-byte length prefix
            if cur and (cur_bytes + nb + 512 * 1024 > limit):
                shards.append(cur)
                cur = []
                cur_bytes = 0
            cur.append(item)
            cur_bytes += nb
        if cur:
            shards.append(cur)
        return shards

    if target_shards is None:
        return _pack_with_limit(max_file_bytes)

    lo, hi = max_file_bytes // 2, max_file_bytes
    best = None
    for _ in range(40):
        mid = (lo + hi) // 2
        s = _pack_with_limit(mid)
        if len(s) == target_shards:
            best = s
            lo = mid + 1  # push shard sizes closer to 4 GiB while keeping exact 339
        elif len(s) > target_shards:
            lo = mid + 1
        else:
            hi = mid - 1
    if best is None:
        raise RuntimeError(f"Could not pack into exact {target_shards} shards under {max_file_bytes} B")
    return best


def build_compression_config() -> dict:
    return {
        "quant_method": "slimquant_w4a8",
        "activation_scheme": "dynamic",
        "ignore": [
            "re:.*self_attn\\.o_proj(?:\\.|$)",
            "re:.*self_attn\\.g_proj(?:\\.|$)",
            "re:.*self_attn\\.b_proj(?:\\.|$)",
            "re:.*self_attn\\.f_a_proj(?:\\.|$)",
            "re:.*self_attn\\.f_b_proj(?:\\.|$)",
            "re:.*self_attn\\.kv_b_proj(?:\\.|$)",
            "re:.*self_attn\\..*_conv1d(?:\\.|$)",
            "re:.*self_attn\\.indexer\\..*",
            "re:.*mlp_res_proj(?:\\.|$)",
            "re:.*self_attention_res_proj(?:\\.|$)",
            "re:.*output_attn_res_proj(?:\\.|$)",
            "re:.*block_sparse_moe\\.gate(?:\\.|$)",
            "re:.*mlp\\.gate(?:\\.|$)",
            "re:.*lm_head(?:\\.|$)",
            "re:.*embed_tokens(?:\\.|$)",
            "re:.*vision_tower.*",
            "re:.*mm_projector.*",
            "re:.*routed_expert_norm(?:\\.|$)",
            "re:.*(?:self_attention|mlp)_res_norm(?:\\.|$)",
            "re:.*output_attn_res_norm(?:\\.|$)",
        ],
        "mixed_precision": {
            "experts": {
                "weight_bits": 4,
                "format": "pack-int4-nibble",
                "scope": "per_channel",
                "modules": [
                    "language_model.model.layers.*.block_sparse_moe.experts.*.w1",
                    "language_model.model.layers.*.block_sparse_moe.experts.*.w2",
                    "language_model.model.layers.*.block_sparse_moe.experts.*.w3",
                    "model.layers.*.mlp.experts.*.w1",
                    "model.layers.*.mlp.experts.*.w2",
                    "model.layers.*.mlp.experts.*.w3",
                ],
            },
            "w8a8_include": {
                "weight_bits": 8,
                "activation_bits": 8,
                "format": "int8-per-channel",
                "scope": "per_channel",
                "activation_scheme": "dynamic_per_token",
                "modules": [
                    "language_model.model.layers.*.self_attn.q_proj",
                    "language_model.model.layers.*.self_attn.k_proj",
                    "language_model.model.layers.*.self_attn.v_proj",
                    "language_model.model.layers.*.self_attn.q_a_proj",
                    "language_model.model.layers.*.self_attn.q_b_proj",
                    "language_model.model.layers.*.self_attn.kv_a_proj_with_mqa",
                    "language_model.model.layers.0.mlp.gate_proj",
                    "language_model.model.layers.0.mlp.up_proj",
                    "language_model.model.layers.0.mlp.down_proj",
                    "language_model.model.layers.*.block_sparse_moe.routed_expert_up_proj",
                    "language_model.model.layers.*.block_sparse_moe.routed_expert_down_proj",
                    "language_model.model.layers.*.block_sparse_moe.shared_experts.up_proj",
                    "language_model.model.layers.*.block_sparse_moe.shared_experts.down_proj",
                    "language_model.model.layers.*.block_sparse_moe.shared_experts.gate_proj",
                    "model.layers.*.self_attn.q_proj",
                    "model.layers.*.self_attn.k_proj",
                    "model.layers.*.self_attn.v_proj",
                    "model.layers.*.self_attn.q_a_proj",
                    "model.layers.*.self_attn.q_b_proj",
                    "model.layers.*.self_attn.kv_a_proj_with_mqa",
                    "model.layers.0.mlp.gate_proj",
                    "model.layers.0.mlp.up_proj",
                    "model.layers.0.mlp.down_proj",
                    "model.layers.*.mlp.routed_expert_up_proj",
                    "model.layers.*.mlp.routed_expert_down_proj",
                    "model.layers.*.mlp.shared_experts.up_proj",
                    "model.layers.*.mlp.shared_experts.down_proj",
                    "model.layers.*.mlp.shared_experts.gate_proj",
                ],
            },
        },
    }


# ============================================================
# Layer quantizer (in-memory on single GPU)
# ============================================================

@torch.no_grad()
def quantize_layer(
    lid: int,
    layer_tensors: Dict[str, torch.Tensor],
    calib_data: Optional[Dict[str, torch.Tensor]],
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    """Quantize all tensors of layer `lid` in-memory on `device`."""
    out: Dict[str, torch.Tensor] = {}
    prefix = f"language_model.model.layers.{lid}"
    lut = _E2M1_FLOAT.to(device)
    is_dsa = lid in DSA_LAYERS

    # Snapshot bit-exact protected tensors
    indexer_ref = {
        k: v.clone() for k, v in layer_tensors.items() if ".self_attn.indexer." in k
    }
    bias_key = f"{prefix}.block_sparse_moe.gate.e_score_correction_bias"
    bias_ref = layer_tensors[bias_key].clone() if bias_key in layer_tensors else None

    # Working copy of dense weights
    dense: Dict[str, torch.Tensor] = {}
    for k, v in layer_tensors.items():
        if _EXPERT_PACKED_RE.match(k) or _EXPERT_SCALE_RE.match(k):
            continue
        dense[k] = v.clone()

    # Pre-compute routed latent Z and top-16 affinity from ORIGINAL unscaled mlp_in & BF16 gate/down_proj
    # BEFORE post_attention_layernorm SmoothQuant modifies dense[...]!
    z_all = None
    scores = None
    topk_mask = None
    mlp_in = calib_data.get("mlp_in") if calib_data else None
    if lid >= 1 and mlp_in is not None:
        moe = f"{prefix}.block_sparse_moe"
        if f"{moe}.routed_expert_down_proj.weight" in dense:
            x_g = mlp_in.to(device).float()
            w_down_g = dense[f"{moe}.routed_expert_down_proj.weight"].to(device).float()
            z_all = x_g @ w_down_g.T
            if f"{moe}.gate.weight" in dense:
                logits = x_g @ dense[f"{moe}.gate.weight"].to(device).float().T
                sc = torch.sigmoid(logits)
                if bias_ref is not None:
                    sc_bias = sc + bias_ref.to(device).float().unsqueeze(0)
                else:
                    sc_bias = sc
                _, topk_idx = torch.topk(sc_bias, k=16, dim=-1)
                scores = sc_bias
                topk_mask = torch.zeros_like(sc_bias, dtype=torch.bool)
                topk_mask.scatter_(1, topk_idx, True)

    # 1) flex_smooth_quant on input_layernorm (SKIP all 24 DSA layers!)
    attn_in = calib_data.get("attn_in") if calib_data else None
    if not is_dsa and attn_in is not None:
        ln_k = f"{prefix}.input_layernorm.weight"
        q_projs = [f"{prefix}.self_attn.{p}.weight" for p in ("q_proj", "k_proj", "v_proj")]
        other_projs = [f"{prefix}.self_attn.{p}.weight" for p in ("f_a_proj", "b_proj", "g_proj") if f"{prefix}.self_attn.{p}.weight" in dense]
        qw = [dense[k].to(device) for k in q_projs]
        aw = [dense[k].to(device) for k in q_projs + other_projs]
        s = search_smooth_scale(attn_in.to(device), qw, aw)
        dense[ln_k] = (dense[ln_k].to(device).float() / s).to(dense[ln_k].dtype).cpu()
        for k in q_projs + other_projs:
            dense[k] = (dense[k].to(device).float() * s.unsqueeze(0)).to(dense[k].dtype).cpu()

    # 2) flex_smooth_quant on post_attention_layernorm
    mlp_in = calib_data.get("mlp_in") if calib_data else None
    if mlp_in is not None:
        pln_k = f"{prefix}.post_attention_layernorm.weight"
        if lid == 0:
            c_keys = [f"{prefix}.mlp.gate_proj.weight", f"{prefix}.mlp.up_proj.weight"]
            qw = [dense[k].to(device) for k in c_keys]
            s = search_smooth_scale(mlp_in.to(device), qw, qw)
            dense[pln_k] = (dense[pln_k].to(device).float() / s).to(dense[pln_k].dtype).cpu()
            for k in c_keys:
                dense[k] = (dense[k].to(device).float() * s.unsqueeze(0)).to(dense[k].dtype).cpu()
        else:
            moe = f"{prefix}.block_sparse_moe"
            q_keys = [
                f"{moe}.shared_experts.gate_proj.weight",
                f"{moe}.shared_experts.up_proj.weight",
                f"{moe}.routed_expert_down_proj.weight",
            ]
            gate_k = f"{moe}.gate.weight"
            qw = [dense[k].to(device) for k in q_keys]
            aw = qw + ([dense[gate_k].to(device)] if gate_k in dense else [])
            s = search_smooth_scale(mlp_in.to(device), qw, aw)
            dense[pln_k] = (dense[pln_k].to(device).float() / s).to(dense[pln_k].dtype).cpu()
            for k in q_keys + ([gate_k] if gate_k in dense else []):
                dense[k] = (dense[k].to(device).float() * s.unsqueeze(0)).to(dense[k].dtype).cpu()

    # 3) flex_smooth_quant on routed_expert_norm -> routed_expert_up_proj (L1..92)
    routed_up_in = calib_data.get("routed_up_in") if calib_data else None
    if lid >= 1 and routed_up_in is not None:
        moe = f"{prefix}.block_sparse_moe"
        rn_k = f"{moe}.routed_expert_norm.weight"
        rup_k = f"{moe}.routed_expert_up_proj.weight"
        if rn_k in dense and rup_k in dense:
            qw = [dense[rup_k].to(device)]
            s = search_smooth_scale(routed_up_in.to(device), qw, qw)
            dense[rn_k] = (dense[rn_k].to(device).float() / s).to(dense[rn_k].dtype).cpu()
            dense[rup_k] = (dense[rup_k].to(device).float() * s.unsqueeze(0)).to(dense[rup_k].dtype).cpu()

    # 4) Quantize 14-class dense weights to W8A8 INT8 ([N, K] int8 + [N, 1] float32)
    for k, v in dense.items():
        if is_w8a8_weight(k):
            q, sc = quant_int8_per_channel_real(v.to(device))
            out[k] = q.cpu()
            out[k[:-len(".weight")] + ".weight_scale"] = sc.cpu()
        else:
            out[k] = v

    # 5) Routed experts (L1..92): SiTU-aware flex_awq_ssz + step=10 SSZ INT4
    if lid >= 1:
        moe = f"{prefix}.block_sparse_moe"
        # Find all experts present in layer_tensors
        exp_ids = sorted({
            int(m.group(1))
            for k in layer_tensors
            if (m := _EXPERT_PACKED_RE.match(k)) is not None
        })
        for eid in exp_ids:
            ep = f"{moe}.experts.{eid}"
            w1 = dequantize_mxfp4_gpu(
                layer_tensors[f"{ep}.w1.weight_packed"].to(device),
                layer_tensors[f"{ep}.w1.weight_scale"].to(device),
                lut,
            )
            w2 = dequantize_mxfp4_gpu(
                layer_tensors[f"{ep}.w2.weight_packed"].to(device),
                layer_tensors[f"{ep}.w2.weight_scale"].to(device),
                lut,
            )
            w3 = dequantize_mxfp4_gpu(
                layer_tensors[f"{ep}.w3.weight_packed"].to(device),
                layer_tensors[f"{ep}.w3.weight_scale"].to(device),
                lut,
            )
            if z_all is not None and topk_mask is not None:
                hit_idx = torch.nonzero(topk_mask[:, eid], as_tuple=False).squeeze(-1)
                if hit_idx.numel() < 32:
                    _, top_aff = torch.topk(scores[:, eid], k=min(32, z_all.shape[0]))
                    sel = torch.unique(torch.cat([hit_idx, top_aff]))[:512]
                else:
                    sel = hit_idx[:512]
                z_e = z_all[sel]
                best_s = search_awq_ssz_situ(z_e, w1, w2, w3, ssz_step=10)
                w3 = w3 / best_s.unsqueeze(1)
                w2 = w2 * best_s.unsqueeze(0)

            for proj, w_mat in (("w1", w1), ("w2", w2), ("w3", w3)):
                q_p, q_s = ssz_int4_quantize_per_row(w_mat, step=10)
                out[f"{ep}.{proj}.weight"] = q_p.cpu()
                out[f"{ep}.{proj}.weight_scale"] = q_s.cpu()

    # 6) Hard bit-exact assertions for DSA indexer & router bias
    for k, ref_t in indexer_ref.items():
        if not torch.equal(out[k], ref_t):
            raise AssertionError(f"DSA indexer tensor {k} was modified!")
    if bias_ref is not None:
        if not torch.equal(out[bias_key], bias_ref):
            raise AssertionError(f"Router bias {bias_key} was modified!")

    return out


# ============================================================
# Worker & CLI entrypoints
# ============================================================

def _worker_shard_range(
    gpu_id: int,
    shard_indices: List[int],
    plan_shards: List[List[dict]],
    input_path: Path,
    output_path: Path,
    calib_dir: Optional[Path],
    num_shards_total: int,
):
    torch.cuda.set_device(gpu_id)
    device = torch.device(f"cuda:{gpu_id}")
    layer_cache: Dict[int, Dict[str, torch.Tensor]] = {}

    for s_idx in shard_indices:
        items = plan_shards[s_idx]
        shard_name = f"model-{s_idx + 1:05d}-of-{num_shards_total:05d}.safetensors"
        dst = output_path / shard_name
        if dst.exists() and dst.stat().st_size > 1024:
            print(f"[GPU {gpu_id}] skip existing {shard_name}", flush=True)
            continue

        # Identify which layers are needed for this shard
        needed_layers = sorted({it["layer_id"] for it in items if it["layer_id"] is not None})
        # Evict layers no longer in needed_layers
        for cached_lid in list(layer_cache.keys()):
            if cached_lid not in needed_layers:
                del layer_cache[cached_lid]

        # Quantize any uncached layer
        for lid in needed_layers:
            if lid in layer_cache:
                continue
            # Gather all source files for layer `lid`
            src_files = sorted({
                it["src_file"]
                for sh in plan_shards
                for it in sh
                if it["layer_id"] == lid
            })
            layer_src: Dict[str, torch.Tensor] = {}
            for sf in src_files:
                with safe_open(input_path / sf, framework="pt", device="cpu") as f:
                    for k in f.keys():
                        if parse_layer_id(k) == lid:
                            layer_src[k] = f.get_tensor(k)
            calib = None
            if calib_dir is not None:
                cp = calib_dir / f"layer_{lid}.pt"
                if cp.exists():
                    calib = torch.load(cp, map_location="cpu", weights_only=True)
            t0 = time.time()
            layer_cache[lid] = quantize_layer(lid, layer_src, calib, device)
            print(f"[GPU {gpu_id}] quantized layer {lid} in {time.time()-t0:.1f}s", flush=True)

        # Assemble shard tensors
        shard_tensors: Dict[str, torch.Tensor] = {}
        non_layer_files: Dict[str, List[dict]] = defaultdict(list)
        for it in items:
            if it["layer_id"] is not None:
                shard_tensors[it["name"]] = layer_cache[it["layer_id"]][it["name"]]
            else:
                non_layer_files[it["src_file"]].append(it)
        for sf, nitems in non_layer_files.items():
            with safe_open(input_path / sf, framework="pt", device="cpu") as f:
                for it in nitems:
                    shard_tensors[it["name"]] = f.get_tensor(it["src_name"])

        tmp = output_path / f".tmp.{shard_name}.{os.getpid()}"
        st_save_file(shard_tensors, str(tmp), metadata={"format": "pt"})
        os.replace(tmp, dst)
        sz_gb = dst.stat().st_size / (1024**3)
        print(f"[GPU {gpu_id}] wrote {shard_name} ({len(shard_tensors)} tensors, {sz_gb:.3f} GiB)", flush=True)


def finalize_checkpoint(input_path: Path, output_path: Path, num_shards: int, num_layers_limit: Optional[int] = None) -> None:
    weight_map: Dict[str, str] = {}
    total_size = 0
    for s_idx in range(num_shards):
        shard_name = f"model-{s_idx + 1:05d}-of-{num_shards:05d}.safetensors"
        sf_path = output_path / shard_name
        if not sf_path.exists():
            raise FileNotFoundError(f"Missing shard during finalize: {sf_path}")
        hdr = read_safetensors_header(sf_path)
        for k, meta in hdr.items():
            if k == "__metadata__":
                continue
            weight_map[k] = shard_name
            off = meta["data_offsets"]
            total_size += off[1] - off[0]

    (output_path / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total_size}, "weight_map": weight_map}, indent=2),
        encoding="utf-8",
    )

    cfg = json.loads((input_path / "config.json").read_text(encoding="utf-8"))
    cfg.pop("quantization_config", None)
    comp_cfg = build_compression_config()
    cfg["compression_config"] = comp_cfg
    if "text_config" in cfg and isinstance(cfg["text_config"], dict):
        cfg["text_config"].pop("quantization_config", None)
        cfg["text_config"]["compression_config"] = comp_cfg
        if num_layers_limit is not None:
            cfg["text_config"]["num_hidden_layers"] = num_layers_limit
            for attr in ("linear_layer_ids", "full_attention_layer_ids"):
                if attr in cfg["text_config"]:
                    cfg["text_config"][attr] = [x for x in cfg["text_config"][attr] if x < num_layers_limit]
    (output_path / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    # Copy non-weight assets
    for item in input_path.iterdir():
        if item.is_file() and not item.name.endswith(".safetensors") and item.name not in ("config.json", "model.safetensors.index.json"):
            shutil.copy2(item, output_path / item.name)
    yaml_src = Path(__file__).resolve().parent / "Kimi-K3.1_best_practice.yaml"
    if yaml_src.exists():
        shutil.copy2(yaml_src, output_path / yaml_src.name)

    print(
        f"FINALIZE_OK: shards={num_shards}, tensors={len(weight_map)}, "
        f"total_size={total_size / (1024**3):.2f} GiB -> {output_path}"
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-path", required=True)
    ap.add_argument("--output-path", required=True)
    ap.add_argument("--calib-dir", default=None)
    ap.add_argument("--plan-path", default="./shard_plan_339.json")
    ap.add_argument("--plan-only", action="store_true")
    ap.add_argument("--finalize-only", action="store_true")
    ap.add_argument("--mini-4layer", action="store_true")
    ap.add_argument("--shard-start", type=int, default=0)
    ap.add_argument("--shard-end", type=int, default=None)
    ap.add_argument("-j", "--num-gpus", type=int, default=8)
    args = ap.parse_args()

    input_path = Path(args.input_path)
    output_path = Path(args.output_path)
    output_path.mkdir(parents=True, exist_ok=True)
    calib_dir = Path(args.calib_dir) if args.calib_dir else None

    if args.mini_4layer:
        expected = build_expected_tensors(input_path, num_layers_limit=4)
        plan_shards = pack_shards(expected, target_shards=None, max_file_bytes=4 * 1024**3)
        num_shards = len(plan_shards)
        print(f"[mini-4layer] planned {len(expected)} tensors into {num_shards} shards")
        _worker_shard_range(0, list(range(num_shards)), plan_shards, input_path, output_path, calib_dir, num_shards)
        finalize_checkpoint(input_path, output_path, num_shards, num_layers_limit=4)
        return 0

    plan_path = Path(args.plan_path)
    if args.plan_only:
        plan_path.parent.mkdir(parents=True, exist_ok=True)
        expected = build_expected_tensors(input_path)
        plan_shards = pack_shards(expected, target_shards=339, max_file_bytes=4 * 1024**3)
        max_bytes = max(sum(x["nbytes"] for x in sh) for sh in plan_shards)
        assert len(plan_shards) == 339, f"Expected 339 shards, got {len(plan_shards)}"
        assert len(expected) == 498082, f"Expected 498082 tensors, got {len(expected)}"
        plan_path.write_text(json.dumps(plan_shards), encoding="utf-8")
        print(
            f"PLAN_OK: shards={len(plan_shards)}, tensors={len(expected)}, "
            f"max_payload={max_bytes / (1024**3):.3f} GiB -> {plan_path}"
        )
        return 0

    plan_shards = json.loads(plan_path.read_text(encoding="utf-8"))
    num_shards = len(plan_shards)
    if args.finalize_only:
        finalize_checkpoint(input_path, output_path, num_shards)
        return 0

    s_start = args.shard_start
    s_end = args.shard_end if args.shard_end is not None else num_shards
    if not (0 <= s_start < s_end <= num_shards):
        raise ValueError(
            f"Invalid shard range [{s_start}, {s_end}) for {num_shards} shards"
        )
    if args.num_gpus <= 0:
        raise ValueError(f"--num-gpus must be > 0, got {args.num_gpus}")
    gpu_count = torch.cuda.device_count()
    if gpu_count <= 0:
        raise RuntimeError("No CUDA devices found")
    shard_ids = list(range(s_start, s_end))
    ngpu = min(args.num_gpus, gpu_count, len(shard_ids))
    chunk = (len(shard_ids) + ngpu - 1) // ngpu
    buckets = [shard_ids[i * chunk:(i + 1) * chunk] for i in range(ngpu) if shard_ids[i * chunk:(i + 1) * chunk]]

    mp.set_start_method("spawn", force=True)
    procs = []
    for gid, b in enumerate(buckets):
        p = mp.Process(
            target=_worker_shard_range,
            args=(gid, b, plan_shards, input_path, output_path, calib_dir, num_shards),
        )
        p.start()
        procs.append(p)
    for p in procs:
        p.join()
        if p.exitcode != 0:
            raise RuntimeError(f"Worker process failed with exitcode={p.exitcode}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
