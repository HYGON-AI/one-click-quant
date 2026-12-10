# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Qwen4-MoE (Qwen4-35B-A3B) structure helpers for MoE-Quant GPTQ.

Mirrors ``qwen3_5_moe_utils``: unpack fused 3D experts into per-expert
``nn.Linear`` so GPTQ / EP work, and patch decoder-layer forward so
``quant.py``'s ``block(h, position_ids=...)`` calling convention succeeds.

Qwen4 specifics vs Qwen3.5:
- Classes live under ``transformers.models.qwen4_moe``
- Hyper-connection expands the last dim to ``hc_count * hidden_size``
- PLE needs token ids; calibration only has embeddings → PLE is disabled
  during GPTQ (PLE / ngram weights stay BF16)
"""

from __future__ import annotations

import gc
import os
from typing import Callable, Dict, List, Optional

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file
from transformers.activations import ACT2FN
from transformers.masking_utils import create_causal_mask
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    Qwen4MoeTextSparseMoeBlock,
    Qwen4MoeTextTopKRouter,
)

from .. import quant_utils


class Qwen4MoeExpertMLP(nn.Module):
    def __init__(self, hidden_dim: int, intermediate_dim: int, act_fn, torch_dtype: torch.dtype):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_dim, intermediate_dim, bias=False, dtype=torch_dtype)
        self.up_proj = nn.Linear(hidden_dim, intermediate_dim, bias=False, dtype=torch_dtype)
        self.down_proj = nn.Linear(intermediate_dim, hidden_dim, bias=False, dtype=torch_dtype)
        self.act_fn = act_fn

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class Qwen4MoeSparseMoeBlockUnpacked(nn.Module):
    """Per-expert MoE block equivalent to ``Qwen4MoeTextSparseMoeBlock``."""

    def __init__(self, config, torch_dtype: torch.dtype):
        super().__init__()
        self.config = config
        self.num_experts = config.num_experts
        self.hidden_dim = config.hidden_size
        self.intermediate_dim = config.moe_intermediate_size
        self.act_fn = ACT2FN[config.hidden_act]

        self.gate = Qwen4MoeTextTopKRouter(config)
        self.gate.weight = nn.Parameter(
            torch.empty((config.num_experts, config.hidden_size), dtype=torch_dtype)
        )

        ep_size = getattr(config, "ep_size", 1)
        if ep_size <= 1 and dist.is_available() and dist.is_initialized():
            ep_size = dist.get_world_size()
        if ep_size > 1:
            if not (dist.is_available() and dist.is_initialized()):
                raise RuntimeError("Expert parallelism requires torch.distributed.")
            assert dist.get_world_size() == ep_size
            assert self.num_experts % ep_size == 0
            self.ep_size = ep_size
            self.experts_per_rank = self.num_experts // ep_size
            self.ep_rank = dist.get_rank()
        else:
            self.ep_size = 1
            self.experts_per_rank = self.num_experts
            self.ep_rank = 0
        self.experts_start_idx = self.ep_rank * self.experts_per_rank
        self.experts_end_idx = self.experts_start_idx + self.experts_per_rank
        self.experts = nn.ModuleList(
            [
                (
                    Qwen4MoeExpertMLP(
                        self.hidden_dim, self.intermediate_dim, self.act_fn, torch_dtype
                    )
                    if self.experts_start_idx <= i < self.experts_end_idx
                    else None
                )
                for i in range(self.num_experts)
            ]
        )
        self.shared_expert = Qwen4MoeExpertMLP(
            config.hidden_size,
            config.shared_expert_intermediate_size,
            self.act_fn,
            torch_dtype,
        )
        self.shared_expert_gate = nn.Linear(
            config.hidden_size, 1, bias=False, dtype=torch_dtype
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        batch_size, sequence_length, hidden_dim = hidden_states.shape
        flat = hidden_states.view(-1, hidden_dim)
        shared = self.shared_expert(flat)
        _, routing_weights, selected_experts = self.gate(flat)
        if self.ep_size > 1:
            expert_out = self._moe_infer_ep(flat, selected_experts, routing_weights)
        else:
            expert_out = self._dispatch_local(flat, selected_experts, routing_weights)
        shared = F.sigmoid(self.shared_expert_gate(flat)) * shared
        return (expert_out + shared).reshape(batch_size, sequence_length, hidden_dim)

    def _dispatch_local(self, flat, selected_experts, routing_weights):
        out = torch.zeros_like(flat)
        with torch.no_grad():
            expert_mask = F.one_hot(selected_experts, num_classes=self.num_experts)
            expert_mask = expert_mask.permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
        for expert_idx in expert_hit:
            expert_idx = int(expert_idx[0])
            top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
            cur = self.experts[expert_idx](flat[token_idx])
            cur = cur * routing_weights[token_idx, top_k_pos, None]
            out.index_add_(0, token_idx, cur.to(out.dtype))
        return out

    @torch.no_grad()
    def _moe_infer_ep(self, x, topk_ids, topk_weight):
        import numpy as np

        cnts = topk_ids.new_zeros((topk_ids.shape[0], self.num_experts))
        cnts.scatter_(1, topk_ids, 1)
        tokens_per_expert = cnts.sum(dim=0)
        idxs = topk_ids.view(-1).argsort()
        sorted_tokens = x[idxs // topk_ids.shape[1]]
        sorted_tokens_shape = sorted_tokens.shape

        tokens_per_ep_rank = tokens_per_expert.view(self.ep_size, -1).sum(dim=1)
        tokens_per_expert_group = tokens_per_expert.new_empty(tokens_per_expert.shape[0])
        dist.all_to_all_single(tokens_per_expert_group, tokens_per_expert)
        output_splits = (
            tokens_per_expert_group.view(self.ep_size, -1).sum(1).cpu().numpy().tolist()
        )
        gathered_tokens = sorted_tokens.new_empty(
            tokens_per_expert_group.sum(dim=0).cpu().item(), sorted_tokens.shape[1]
        )
        input_split_sizes = tokens_per_ep_rank.cpu().numpy().tolist()
        dist.all_to_all(
            list(gathered_tokens.split(output_splits)),
            list(sorted_tokens.split(input_split_sizes)),
        )
        tokens_per_expert_post_gather = tokens_per_expert_group.view(
            self.ep_size, self.experts_per_rank
        ).sum(dim=0)
        gatherd_idxs = np.zeros(shape=(gathered_tokens.shape[0],), dtype=np.int32)
        s = 0
        for i, k in enumerate(tokens_per_expert_group.cpu().numpy()):
            gatherd_idxs[s : s + k] = i % self.experts_per_rank
            s += k
        gatherd_idxs = gatherd_idxs.argsort()
        sorted_tokens = gathered_tokens[gatherd_idxs]
        tokens_per_expert = tokens_per_expert_post_gather.cpu().numpy()

        outputs = []
        start_idx = 0
        for i, num_tokens in enumerate(tokens_per_expert):
            end_idx = start_idx + num_tokens
            if num_tokens == 0:
                continue
            expert = self.experts[self.experts_start_idx + i]
            outputs.append(expert(sorted_tokens[start_idx:end_idx]))
            start_idx = end_idx
        outs = (
            torch.cat(outputs, dim=0)
            if outputs
            else sorted_tokens.new_empty(0, sorted_tokens.shape[1])
        )
        new_x = torch.empty_like(outs)
        new_x[gatherd_idxs] = outs
        gathered_tokens = new_x.new_empty(*sorted_tokens_shape)
        dist.all_to_all(
            list(gathered_tokens.split(input_split_sizes)),
            list(new_x.split(output_splits)),
        )
        outs = gathered_tokens
        new_x = torch.empty_like(outs)
        new_x[idxs] = outs
        return (
            new_x.view(*topk_ids.shape, -1)
            .type(topk_weight.dtype)
            .mul_(topk_weight.unsqueeze(dim=-1))
            .sum(dim=1)
            .type(new_x.dtype)
        )


def get_text_backbone(model) -> nn.Module:
    inner = model.model
    return getattr(inner, "language_model", inner)


def _apply_interleaved_mrope(freqs: torch.Tensor, mrope_section) -> torch.Tensor:
    freqs_t = freqs[0]
    for dim, offset in enumerate((1, 2), start=1):
        length = mrope_section[dim] * 3
        idx = slice(offset, length, 3)
        freqs_t[..., idx] = freqs[dim, ..., idx]
    return freqs_t


def _compute_rope_embeddings(config, hidden_states, position_ids):
    rope_params = config.rope_parameters
    if isinstance(rope_params, dict):
        theta = rope_params.get("rope_theta", getattr(config, "rope_theta", 10000.0))
        partial_rotary_factor = rope_params.get("partial_rotary_factor", 1.0)
        mrope_section = rope_params.get("mrope_section", [11, 11, 10])
    else:
        theta = getattr(rope_params, "rope_theta", getattr(config, "rope_theta", 10000.0))
        partial_rotary_factor = getattr(rope_params, "partial_rotary_factor", 1.0)
        mrope_section = getattr(rope_params, "mrope_section", [11, 11, 10])
    head_dim = getattr(config, "head_dim", None) or (
        config.hidden_size // config.num_attention_heads
    )
    dim = int(head_dim * partial_rotary_factor)
    inv_freq = 1.0 / (
        theta
        ** (
            torch.arange(0, dim, 2, dtype=torch.int64)
            .to(device=hidden_states.device, dtype=torch.float)
            / dim
        )
    )
    if position_ids.ndim == 2:
        position_ids = position_ids[None, ...].expand(3, position_ids.shape[0], -1)
    inv_freq_expanded = inv_freq[None, None, :, None].float().expand(
        3, position_ids.shape[1], -1, 1
    )
    position_ids_expanded = position_ids[:, :, None, :].float()
    freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(2, 3)
    freqs = _apply_interleaved_mrope(freqs, mrope_section)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos().to(dtype=hidden_states.dtype), emb.sin().to(dtype=hidden_states.dtype)


def _patch_decoder_layer_forward(model, config):
    from transformers.masking_utils import (
        create_compression_mask,
        create_recurrent_attention_mask,
    )

    hc = int(getattr(config, "hc_count", 1) or 1)
    hidden = int(config.hidden_size)
    for block in get_text_backbone(model).layers:
        # GPTQ calib does not carry token ids; drop PLE so forward stays well-defined.
        if getattr(block, "ple", None) is not None:
            block.ple = None
        original_forward = block.forward

        def make_forward(blk, orig):
            def forward(
                hidden_states,
                position_embeddings=None,
                attention_mask=None,
                position_ids=None,
                cache=None,
                past_key_values=None,
                ple_input_ids=None,
                conv_mask=None,
                **kwargs,
            ):
                del past_key_values, ple_input_ids
                if hidden_states.shape[-1] == hidden:
                    hidden_states = hidden_states.repeat(1, 1, hc)
                batch, seq = hidden_states.shape[0], hidden_states.shape[1]
                base = hidden_states[..., :hidden]
                if position_ids is not None and position_ids.ndim == 2:
                    rope_position_ids = position_ids[None, ...].expand(
                        3, position_ids.shape[0], -1
                    )
                    text_position_ids = position_ids
                else:
                    rope_position_ids = position_ids
                    text_position_ids = None
                if position_embeddings is None and rope_position_ids is not None:
                    position_embeddings = _compute_rope_embeddings(
                        config, base, rope_position_ids
                    )
                # Match TextModel.forward mask routing for linear vs indexed layers.
                pad_mask = torch.ones(
                    batch, seq, dtype=torch.bool, device=hidden_states.device
                )
                if conv_mask is None:
                    try:
                        conv_mask = create_recurrent_attention_mask(
                            config=config,
                            inputs_embeds=base,
                            attention_mask=pad_mask,
                            cache=None,
                        )
                    except Exception:
                        conv_mask = pad_mask
                if attention_mask is None:
                    try:
                        attention_mask = create_compression_mask(
                            config=config,
                            inputs_embeds=base,
                            attention_mask=pad_mask,
                            cache=None,
                        )
                    except Exception:
                        attention_mask = create_causal_mask(
                            config=config,
                            inputs_embeds=base,
                            attention_mask=pad_mask,
                            cache=None,
                            position_ids=text_position_ids,
                        )
                result = orig(
                    hidden_states,
                    position_embeddings=position_embeddings,
                    attention_mask=attention_mask,
                    conv_mask=conv_mask,
                    cache=cache,
                    **kwargs,
                )
                return result if isinstance(result, tuple) else (result,)

            return forward

        block.forward = make_forward(block, original_forward)


def prepare_qwen4_moe_model(model, config, torch_dtype: torch.dtype) -> None:
    for block in get_text_backbone(model).layers:
        if isinstance(block.mlp, Qwen4MoeTextSparseMoeBlock):
            block.mlp = Qwen4MoeSparseMoeBlockUnpacked(config, torch_dtype)
    _patch_decoder_layer_forward(model, config)


def count_mtp_shards(weight_map: dict[str, str]) -> int:
    return len({fname for key, fname in weight_map.items() if key.startswith("mtp.")})


def count_visual_shards(weight_map: dict[str, str]) -> int:
    return len(
        {fname for key, fname in weight_map.items() if key.startswith("model.visual.")}
    )


def _save_passthrough_prefix(
    weight_dir: str,
    weight_map: dict[str, str],
    packed_model_path: str,
    next_shard_id: int,
    num_output_shards: int,
    safetensors_index: dict[str, str],
    prefix: str,
) -> int:
    keys = {key for key in weight_map if key.startswith(prefix)}
    if not keys:
        return next_shard_id
    for fname in sorted({weight_map[key] for key in keys}):
        fpath = os.path.join(weight_dir, fname)
        tensors = {}
        with safe_open(fpath, framework="pt", device="cpu") as f:
            for key in f.keys():
                if key.startswith(prefix):
                    tensors[key] = f.get_tensor(key)
        if not tensors:
            continue
        if not quant_utils.can_dequantize_from_fp8(tensors):
            raise RuntimeError(f"FP8 {prefix} weight missing scale in {fname}")
        quant_utils.dequantize_state_dict(tensors, torch.bfloat16)
        for key, tensor in list(tensors.items()):
            if tensor.is_floating_point() and tensor.dtype != torch.bfloat16:
                tensors[key] = tensor.to(torch.bfloat16)
        shard_path = f"model-{next_shard_id:05}-of-{num_output_shards:05}.safetensors"
        save_file(tensors, os.path.join(packed_model_path, shard_path))
        for key in tensors:
            safetensors_index[key] = shard_path
        next_shard_id += 1
    return next_shard_id


def save_visual_weights(
    weight_dir, weight_map, packed_model_path, next_shard_id, num_output_shards, safetensors_index
) -> int:
    return _save_passthrough_prefix(
        weight_dir,
        weight_map,
        packed_model_path,
        next_shard_id,
        num_output_shards,
        safetensors_index,
        "model.visual.",
    )


def save_ple_weights(
    weight_dir, weight_map, packed_model_path, next_shard_id, num_output_shards, safetensors_index
) -> int:
    """Copy PLE / ngram tensors verbatim.

    GPTQ calib disables ``block.ple`` (no token ids), so those modules are absent
    from the packing graph and must be streamed from the source checkpoint.
    """
    keys = {
        key
        for key in weight_map
        if ".ple." in key or "ngram_embedding" in key
    }
    if not keys:
        return next_shard_id
    # Reuse shard grouping via temporary filtered weight_map.
    filtered = {k: weight_map[k] for k in keys}
    # Group by source shard and emit one output shard per source shard.
    for fname in sorted(set(filtered.values())):
        fpath = os.path.join(weight_dir, fname)
        tensors = {}
        with safe_open(fpath, framework="pt", device="cpu") as f:
            for key in f.keys():
                if key in filtered:
                    tensors[key] = f.get_tensor(key)
        if not tensors:
            continue
        if not quant_utils.can_dequantize_from_fp8(tensors):
            raise RuntimeError(f"FP8 PLE weight missing scale in {fname}")
        quant_utils.dequantize_state_dict(tensors, torch.bfloat16)
        for key, tensor in list(tensors.items()):
            if tensor.is_floating_point() and tensor.dtype != torch.bfloat16:
                tensors[key] = tensor.to(torch.bfloat16)
        shard_path = f"model-{next_shard_id:05}-of-{num_output_shards:05}.safetensors"
        save_file(tensors, os.path.join(packed_model_path, shard_path))
        for key in tensors:
            safetensors_index[key] = shard_path
        next_shard_id += 1
    print(f"[INFO] PLE/ngram BF16 tensors copied: {len(keys)}")
    return next_shard_id


def _module_name_from_weight_key(key: str) -> str:
    return key[: -len(".weight")] if key.endswith(".weight") else key


def save_mtp_weights(
    weight_dir: str,
    weight_map: dict[str, str],
    packed_model_path: str,
    next_shard_id: int,
    num_output_shards: int,
    safetensors_index: dict[str, str],
    mtp_int8_ignore: Optional[List[str]] = None,
    mtp_pack_int8: Optional[Callable[[torch.Tensor], Dict[str, torch.Tensor]]] = None,
    mtp_pack_int4: Optional[Callable[[torch.Tensor], Dict[str, torch.Tensor]]] = None,
    mtp_int4_targets: Optional[List[str]] = None,
) -> int:
    """Copy ``mtp.*``, optionally RTN-quantizing Linears / fused experts."""
    from .base import ModelAdapter

    keys = {key for key in weight_map if key.startswith("mtp.")}
    if not keys:
        return next_shard_id

    num_int4 = 0
    num_int8 = 0
    for fname in sorted({weight_map[key] for key in keys}):
        fpath = os.path.join(weight_dir, fname)
        tensors: Dict[str, torch.Tensor] = {}
        with safe_open(fpath, framework="pt", device="cpu") as f:
            for key in f.keys():
                if key.startswith("mtp."):
                    tensors[key] = f.get_tensor(key)
        if not tensors:
            continue
        if not quant_utils.can_dequantize_from_fp8(tensors):
            raise RuntimeError(f"FP8 mtp weight missing scale in {fname}")
        quant_utils.dequantize_state_dict(tensors, torch.bfloat16)

        packed: Dict[str, torch.Tensor] = {}
        if mtp_pack_int8 is not None:
            # Fused experts → per-expert INT4 (or INT8 if not targeted).
            for fused_key in sorted(
                k
                for k in list(tensors)
                if k.endswith(".mlp.experts.gate_up_proj")
                or k.endswith(".mlp.experts.down_proj")
            ):
                weight = tensors.pop(fused_key)
                if weight.ndim != 3:
                    tensors[fused_key] = weight
                    continue
                head = fused_key.rsplit(".", 1)[0]  # ...experts
                n_exp = weight.shape[0]
                for e in range(n_exp):
                    if fused_key.endswith("gate_up_proj"):
                        half = weight.shape[1] // 2
                        slices = {
                            f"{head}.{e}.gate_proj": weight[e, :half].contiguous(),
                            f"{head}.{e}.up_proj": weight[e, half:].contiguous(),
                        }
                    else:
                        slices = {f"{head}.{e}.down_proj": weight[e].contiguous()}
                    for mod, w2d in slices.items():
                        use_int4 = mtp_pack_int4 is not None and ModelAdapter.match_ignore(
                            mod, mtp_int4_targets or []
                        )
                        pack_fn = mtp_pack_int4 if use_int4 else mtp_pack_int8
                        for name, value in pack_fn(w2d.float()).items():
                            packed[f"{mod}.{name}"] = value
                        if use_int4:
                            num_int4 += 1
                        else:
                            num_int8 += 1

            for key in sorted(k for k in list(tensors) if k.endswith(".weight")):
                weight = tensors[key]
                module_name = _module_name_from_weight_key(key)
                if weight.ndim != 2 or ModelAdapter.match_ignore(
                    module_name, mtp_int8_ignore or []
                ):
                    continue
                use_int4 = mtp_pack_int4 is not None and ModelAdapter.match_ignore(
                    module_name, mtp_int4_targets or []
                )
                pack_fn = mtp_pack_int4 if use_int4 else mtp_pack_int8
                for name, value in pack_fn(weight.float()).items():
                    packed[f"{module_name}.{name}"] = value
                del tensors[key]
                if use_int4:
                    num_int4 += 1
                else:
                    num_int8 += 1

        for key, tensor in list(tensors.items()):
            if tensor.is_floating_point() and tensor.dtype != torch.bfloat16:
                tensors[key] = tensor.to(torch.bfloat16)
        tensors.update(packed)
        shard_path = f"model-{next_shard_id:05}-of-{num_output_shards:05}.safetensors"
        save_file(tensors, os.path.join(packed_model_path, shard_path))
        for key in tensors:
            safetensors_index[key] = shard_path
        next_shard_id += 1
        del tensors, packed
        gc.collect()

    if mtp_pack_int8 is not None:
        print(f"[INFO] MTP RTN INT4 modules: {num_int4}")
        print(f"[INFO] MTP RTN INT8 modules: {num_int8}")
    return next_shard_id
