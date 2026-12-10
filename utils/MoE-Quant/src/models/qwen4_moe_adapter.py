# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Qwen4-MoE (Qwen4-35B-A3B) model adapter for MoE-Quant GPTQ."""

from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Optional, Tuple

import torch

from .base import ModelAdapter


class Qwen4MoeAdapter(ModelAdapter):
    """Adapter for ``qwen4_moe`` / ``Qwen4MoeForConditionalGeneration``.

    Builds the text-only ``Qwen4MoeForCausalLM`` for GPTQ, maps multimodal
    checkpoint keys (``model.language_model.*``), unpacks fused experts, and
    RTN-packs MTP at export time (``--mtp-int4``).
    """

    name = "qwen4_moe"
    supports_mtp_int8 = True
    supports_mtp_int4 = True

    _TEXT_ONLY_PREFIX = "model."
    _MULTIMODAL_PREFIX = "model.language_model."
    _PACKED_EXPERT_RE = re.compile(
        r"^(?P<head>.+\.mlp\.experts)\.(?P<idx>\d+)\.(?P<proj>gate_proj|up_proj|down_proj)\.weight$"
    )

    def __init__(self, config: Optional[Any] = None):
        super().__init__(config)
        text_config = getattr(config, "text_config", None)
        self.is_multimodal = text_config is not None
        self.text_config = text_config if text_config is not None else config

    @classmethod
    def matches(cls, config: Any) -> bool:
        model_type = getattr(config, "model_type", None)
        if model_type in ("qwen4_moe", "qwen4_moe_text"):
            return True
        text_config = getattr(config, "text_config", None)
        return getattr(text_config, "model_type", None) == "qwen4_moe_text"

    @property
    def _language_prefix(self) -> str:
        return self._MULTIMODAL_PREFIX if self.is_multimodal else self._TEXT_ONLY_PREFIX

    def get_layer_prefix(self, block_idx: int) -> str:
        return f"{self._language_prefix}layers.{block_idx}."

    def get_module_prefix(self, block_idx: int) -> str:
        return f"model.layers.{block_idx}."

    def embedding_weight_key(self) -> str:
        return f"{self._language_prefix}embed_tokens.weight"

    def get_final_tensor_keys(self) -> List[str]:
        # Qwen4 has no final RMSNorm; residual collapse is hyper_connection_mixer.
        p = self._language_prefix
        return [
            "lm_head.weight",
            f"{p}hyper_connection_mixer.hc_norm.weight",
            f"{p}hyper_connection_mixer.input_mix_weight_down.weight",
            f"{p}hyper_connection_mixer.input_mix_weight_up.weight",
        ]

    def get_embedding_module(self, model: torch.nn.Module) -> torch.nn.Module:
        from . import qwen4_moe_utils

        return qwen4_moe_utils.get_text_backbone(model).embed_tokens

    def get_transformer_layers(self, model: torch.nn.Module):
        from . import qwen4_moe_utils

        return qwen4_moe_utils.get_text_backbone(model).layers

    def _packed_expert_key(self, model_key: str) -> Optional[str]:
        match = self._PACKED_EXPERT_RE.match(model_key)
        if match is None:
            return None
        fused = (
            "gate_up_proj"
            if match.group("proj") in ("gate_proj", "up_proj")
            else "down_proj"
        )
        return f"{match.group('head')}.{fused}"

    def checkpoint_keys_for_model_key(
        self, model_key: str, weight_map: Dict[str, str]
    ) -> List[str]:
        if model_key in weight_map:
            return [model_key]
        packed_key = self._packed_expert_key(model_key)
        if packed_key is not None and packed_key in weight_map:
            return [packed_key]
        return [model_key]

    def _unpack_expert_tensor(
        self, model_key: str, logical: Dict[str, torch.Tensor]
    ) -> Optional[torch.Tensor]:
        match = self._PACKED_EXPERT_RE.match(model_key)
        if match is None:
            return None
        packed_key = self._packed_expert_key(model_key)
        packed = logical.get(packed_key)
        if packed is None:
            return None
        if packed.ndim != 3:
            raise ValueError(
                f"Packed expert tensor {packed_key} must be rank-3, got {tuple(packed.shape)}"
            )
        expert_idx = int(match.group("idx"))
        projection = match.group("proj")
        if expert_idx >= packed.shape[0]:
            raise ValueError(
                f"{model_key} expert {expert_idx} out of range for {packed_key}"
            )
        if projection == "down_proj":
            return packed[expert_idx].contiguous()
        half = packed.shape[1] // 2
        rows = slice(None, half) if projection == "gate_proj" else slice(half, None)
        return packed[expert_idx, rows].contiguous()

    def materialize_state_dict(
        self,
        physical_state_dict: Dict[str, torch.Tensor],
        model_keys: Iterable[str],
        dtype: torch.dtype,
        expected_shapes: Optional[Dict[str, Tuple[int, ...]]] = None,
    ) -> Dict[str, torch.Tensor]:
        from .. import quant_utils

        logical = dict(physical_state_dict)
        for key in logical:
            if key.endswith((".mlp.experts.gate_up_proj", ".mlp.experts.down_proj")):
                if logical[key].dtype in quant_utils.FP8_DTYPES:
                    raise NotImplementedError(
                        f"FP8 fused experts ({key}) not supported; dequantize to BF16 first."
                    )
        if not quant_utils.can_dequantize_from_fp8(logical):
            raise RuntimeError("FP8 weight missing matching *_scale_inv.")
        quant_utils.dequantize_state_dict(logical, dtype)

        result: Dict[str, torch.Tensor] = {}
        for key in model_keys:
            tensor = logical.get(key)
            if tensor is None:
                tensor = self._unpack_expert_tensor(key, logical)
            if tensor is None:
                continue
            expected = (expected_shapes or {}).get(key)
            if expected is not None and tuple(tensor.shape) != tuple(expected):
                raise ValueError(
                    f"Qwen4 tensor {key} has shape {tuple(tensor.shape)}, expected {tuple(expected)}"
                )
            result[key] = tensor
        return result

    def prepare_config(self, config: Any, world_size: int) -> None:
        self.text_config.ep_size = world_size

    def validate_quantization_args(self, args: Any) -> None:
        if args.bits != 4:
            raise ValueError("Qwen4-MoE Mixed-W4A8 GPTQ expects --bits 4.")
        if getattr(args, "group_size", None) is not None:
            raise ValueError("Qwen4-MoE Mixed-W4A8 uses channel-wise scales; omit --group_size.")

    def validate_packing_args(self, args: Any) -> None:
        if args.activation_bits not in (8, 16):
            raise ValueError("Qwen4-MoE packing supports --activation-bits 8 or 16.")

    def build_empty_model(
        self,
        config: Any,
        dtype: torch.dtype,
        attn_implementation: Optional[str] = None,
    ):
        return super().build_empty_model(self.text_config, dtype, attn_implementation)

    def prepare_model(self, model, config: Any, dtype) -> None:
        from . import qwen4_moe_utils

        qwen4_moe_utils.prepare_qwen4_moe_model(model, self.text_config, dtype)

    def default_ignore_rules(self) -> List[str]:
        prefix = re.escape(self._language_prefix)
        return [
            "lm_head",
            f"re:{prefix}embed_tokens.*",
            r"re:.*visual.*",
            r"re:.*(?:input|post_attention)_layernorm.*",
            r"re:.*\.norm\.weight$",
            r"re:.*self_attn\.(?:k_norm|q_norm).*",
            r"re:.*self_attn\.o_proj(?:\.|$)",
            r"re:.*linear_attn\.out_proj(?:\.|$)",
            r"re:.*linear_attn\.in_proj_a(?:\.|$)",
            r"re:.*linear_attn\.in_proj_b(?:\.|$)",
            r"re:.*linear_attn\.conv1d(?:\.|$)",
            r"re:.*linear_attn\.A_log$",
            r"re:.*linear_attn\.dt_bias$",
            r"re:.*mlp\.gate(?:\.|$)",
            r"re:.*shared_expert_gate(?:\.|$)",
            r"re:.*hyper_connection.*",
            r"re:.*indexer.*",
            # PLE / ngram are Embeddings — GPTQ cannot target them; keep BF16.
            r"re:.*ple\..*",
            r"re:.*ngram_embedding.*",
            # MTP handled at pack (--mtp-int4); skip GPTQ graph.
            r"re:^mtp\..*",
        ]

    def legacy_ignore_rules(self) -> List[str]:
        return [
            r"re:.*self_attn\.(q|k|v|o)_proj$",
            r"re:.*linear_attn\.in_proj_qkv$",
            r"re:.*linear_attn\.in_proj_z$",
            r"re:.*linear_attn\.in_proj_a$",
            r"re:.*linear_attn\.in_proj_b$",
            r"re:.*linear_attn\.out_proj$",
            r"re:.*mlp\.gate$",
            r"re:.*mlp\.shared_expert\.(gate|up|down)_proj$",
            r"re:.*mlp\.shared_expert_gate$",
        ]

    def mtp_int4_targets(self) -> List[str]:
        return [
            r"re:^mtp\.layers\.\d+\.mlp\.experts\.\d+\.(?:gate_proj|up_proj|down_proj)$",
            r"re:^mtp\.layers\.\d+\.mlp\.experts\.(?:gate_up_proj|down_proj)$",
        ]

    def mtp_int8_ignore(self, rules: Iterable[str]) -> List[str]:
        # GPTQ default_ignore blanks all of ``mtp.*``; for MTP RTN packing we must
        # drop that blanket rule and only keep structural BF16 targets.
        drop = {r"re:^mtp\..*"}
        out = [r for r in rules if r not in drop]
        extra = [
            r"re:^mtp\.fc_.*",
            r"re:^mtp\.pre_fc_norm_.*",
            r"re:^mtp\..*hyper_connection.*",
            r"re:^mtp\.layers\.\d+\.mlp\.gate(?:\.|$)",
            r"re:^mtp\.layers\.\d+\.mlp\.shared_expert_gate(?:\.|$)",
            r"re:^mtp\.layers\.\d+\.self_attn\.o_proj(?:\.|$)",
            r"re:^mtp\.layers\.\d+\.self_attn\.(?:q_norm|k_norm)(?:\.|$)",
            r"re:^mtp\.layers\.\d+\.self_attn\.indexer.*",
            r"re:^mtp\..*\.norm\.weight$",
        ]
        for rule in extra:
            if rule not in out:
                out.append(rule)
        return out

    def count_extra_shards(self, weight_map: Dict[str, str]) -> int:
        from . import qwen4_moe_utils

        n = qwen4_moe_utils.count_mtp_shards(weight_map)
        # One output shard per source shard that holds PLE/ngram tensors.
        ple_shards = {
            fname
            for key, fname in weight_map.items()
            if ".ple." in key or "ngram_embedding" in key
        }
        n += len(ple_shards)
        if self.is_multimodal:
            n += qwen4_moe_utils.count_visual_shards(weight_map)
        return n

    def save_extra_weights(
        self,
        weight_dir: str,
        weight_map: Dict[str, str],
        packed_model_path: str,
        next_shard_id: int,
        num_output_shards: int,
        safetensors_index: Dict[str, str],
        mtp_int8_ignore=None,
        mtp_pack_int8=None,
        mtp_pack_int4=None,
        **kwargs,
    ) -> int:
        del kwargs
        from . import qwen4_moe_utils

        next_shard_id = qwen4_moe_utils.save_mtp_weights(
            weight_dir,
            weight_map,
            packed_model_path,
            next_shard_id,
            num_output_shards,
            safetensors_index,
            mtp_int8_ignore=mtp_int8_ignore,
            mtp_pack_int8=mtp_pack_int8,
            mtp_pack_int4=mtp_pack_int4,
            mtp_int4_targets=self.mtp_int4_targets(),
        )
        next_shard_id = qwen4_moe_utils.save_ple_weights(
            weight_dir,
            weight_map,
            packed_model_path,
            next_shard_id,
            num_output_shards,
            safetensors_index,
        )
        if self.is_multimodal:
            next_shard_id = qwen4_moe_utils.save_visual_weights(
                weight_dir,
                weight_map,
                packed_model_path,
                next_shard_id,
                num_output_shards,
                safetensors_index,
            )
        return next_shard_id
