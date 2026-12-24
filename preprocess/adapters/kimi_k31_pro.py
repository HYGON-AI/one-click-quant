# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Kimi-K3.1-Pro Flex groups for the fused MXFP4 loader."""

from __future__ import annotations

import re

from preprocess.adapters.base import ModelAdapter


class KimiK31ProAdapter(ModelAdapter):
    name = "kimi_k31_pro"
    # The reference K3.1 pack searched with the same full-sample statistic it
    # absorbed, and kept the first minimum (including the identity baseline).
    awq_use_scale_statistic = True
    keep_first_search_minimum = True

    def resolve_up_down(self, up_module):
        if re.search(r"\.experts\.\d+\.w3$", up_module):
            return up_module.removesuffix(".w3") + ".w2"
        if up_module.endswith(".up_proj"):
            return up_module.removesuffix(".up_proj") + ".down_proj"
        return None

    def build_ln_fuse_map(self, cfg, num_layers=None):
        """QuaRot LN fuse map, including BF16 gates and DSA indexer projections."""
        cache_key = (id(cfg), num_layers)
        cached = getattr(self, "_ln_fuse_cache", {}).get(cache_key)
        if cached is not None:
            return cached
        linear = cfg.get("linear_attn_config") or {}
        dsa = cfg.get("dsa_config") or {}
        groups = {}
        for i in range(cfg["num_hidden_layers"] if num_layers is None else num_layers):
            prefix = f"language_model.model.layers.{i}"
            attn = f"{prefix}.self_attn"
            # KDA and DSA use one-based layer numbers in the checkpoint.
            if i + 1 in linear.get("kda_layers", []):
                inputs = ["q_proj", "k_proj", "v_proj", "f_a_proj", "b_proj"]
                inputs.append("g_proj" if linear.get("use_full_rank_gate") else "g_a_proj")
            else:
                inputs = ["q_a_proj", "kv_a_proj_with_mqa"]
                if cfg.get("mla_use_output_gate"):
                    inputs.append("g_proj")
                has_indexer = dsa.get("index_topk") is not None and i + 1 in dsa.get("dsa_layers", [])
                if has_indexer:
                    inputs.extend(["indexer.wk", "indexer.weights_proj"])
                groups[f"{attn}.q_a_layernorm"] = [f"{attn}.q_b_proj"]
                if has_indexer:
                    groups[f"{attn}.q_a_layernorm"].append(f"{attn}.indexer.wq_b")
                groups[f"{attn}.kv_a_layernorm"] = [f"{attn}.kv_b_proj"]
            groups[f"{prefix}.input_layernorm"] = [f"{attn}.{name}" for name in inputs]
            if i < cfg.get("first_k_dense_replace", 1):
                mlp = [f"{prefix}.mlp.gate_proj", f"{prefix}.mlp.up_proj"]
            else:
                moe = f"{prefix}.block_sparse_moe"
                # Match ModelSlim: post_attn consumers read full hidden (7168).
                # Latent MoE experts.w* read routed_expert_hidden_size (3584)
                # after routed_expert_down_proj, so they must NOT sit here.
                mlp = [
                    f"{moe}.gate", f"{moe}.shared_experts.gate_proj",
                    f"{moe}.shared_experts.up_proj", f"{moe}.routed_expert_down_proj",
                ]
                if cfg.get("latent_moe_use_norm"):
                    groups[f"{moe}.routed_expert_norm"] = [f"{moe}.routed_expert_up_proj"]
            groups[f"{prefix}.post_attention_layernorm"] = mlp
            if cfg.get("use_attn_residuals"):
                groups[f"{prefix}.self_attention_res_norm"] = [
                    f"{prefix}.self_attention_res_proj"
                ]
                groups[f"{prefix}.mlp_res_norm"] = [f"{prefix}.mlp_res_proj"]
        # These tensors are outside decoder layers and are handled by the
        # global pass in both pipeline and fused_RTN.
        groups["language_model.model.norm"] = ["language_model.lm_head"]
        if cfg.get("use_attn_residuals"):
            groups["language_model.model.output_attn_res_norm"] = [
                "language_model.model.output_attn_res_proj"
            ]
        if not hasattr(self, "_ln_fuse_cache"):
            self._ln_fuse_cache = {}
        self._ln_fuse_cache[cache_key] = groups
        return groups

    def build_rotate_pairs(self, cfg, **kwargs):
        block_size = int(kwargs.get("block_size", 32))
        num_layers = int(kwargs.get("num_layers") or cfg["num_hidden_layers"])
        num_experts = int(kwargs.get("num_experts") or cfg.get("num_experts") or 0)
        linear = cfg.get("linear_attn_config") or {}
        dsa = cfg.get("dsa_config") or {}
        hidden = int(cfg["hidden_size"])
        q_lora = int(cfg.get("q_lora_rank") or 0)
        kv_lora = int(cfg.get("kv_lora_rank") or 0)
        qk_rope = int(cfg.get("qk_rope_head_dim") or 0)

        meta = {
            "rot": {"size": hidden, "mode": "hadamard", "block_size": block_size},
            "qk_rope": qk_rope,
        }
        if q_lora:
            meta["rot_b_proj"] = {
                "size": q_lora, "mode": "block_hadamard_shifted", "block_size": block_size,
            }
        if kv_lora:
            meta["rot_kv"] = {
                "size": kv_lora, "mode": "hadamard", "block_size": block_size,
            }
        latent = cfg.get("routed_expert_hidden_size")
        if latent:
            meta["rot_latent"] = {
                "size": int(latent), "mode": "hadamard", "block_size": block_size,
            }

        pre_left = {"mm_projector.rot_proj": "rot"}
        pre_right = {
            "language_model.model.embed_tokens": "rot",
            "language_model.lm_head": "rot",
        }
        pairs = [(pre_left, pre_right)]
        hidden_left, hidden_right = {}, {}
        b_left, b_right = {}, {}
        kv_left, kv_right = {}, {}
        latent_left, latent_right = {}, {}

        for i in range(num_layers):
            prefix = f"language_model.model.layers.{i}"
            attn = f"{prefix}.self_attn"
            kda = i + 1 in linear.get("kda_layers", [])
            has_indexer = (
                not kda and dsa.get("index_topk") is not None
                and i + 1 in dsa.get("dsa_layers", [])
            )
            if kda:
                inputs = ["q_proj", "k_proj", "v_proj", "f_a_proj", "b_proj"]
                inputs.append("g_proj" if linear.get("use_full_rank_gate") else "g_a_proj")
            else:
                inputs = ["q_a_proj", "kv_a_proj_with_mqa"]
                if cfg.get("mla_use_output_gate"):
                    inputs.append("g_proj")
                if has_indexer:
                    inputs.extend(["indexer.wk", "indexer.weights_proj"])

            for name in inputs:
                hidden_right[f"{attn}.{name}"] = "rot"
            if i < int(cfg.get("first_k_dense_replace", 1)):
                hidden_right[f"{prefix}.mlp.gate_proj"] = "rot"
                hidden_right[f"{prefix}.mlp.up_proj"] = "rot"
                hidden_left[f"{prefix}.mlp.down_proj"] = "rot"
            else:
                moe = f"{prefix}.block_sparse_moe"
                hidden_right.update({
                    f"{moe}.gate": "rot",
                    f"{moe}.shared_experts.gate_proj": "rot",
                    f"{moe}.shared_experts.up_proj": "rot",
                    f"{moe}.routed_expert_down_proj": "rot",
                })
                hidden_left.update({
                    f"{moe}.shared_experts.down_proj": "rot",
                    f"{moe}.routed_expert_up_proj": "rot",
                })
                if latent:
                    for expert in range(num_experts):
                        ep = f"{moe}.experts.{expert}"
                        latent_right[f"{ep}.w1"] = "rot_latent"
                        latent_right[f"{ep}.w3"] = "rot_latent"
                        latent_left[f"{ep}.w2"] = "rot_latent"
            hidden_left[f"{attn}.o_proj"] = "rot"
            if cfg.get("use_attn_residuals"):
                hidden_right[f"{prefix}.self_attention_res_proj"] = "rot"
                hidden_right[f"{prefix}.mlp_res_proj"] = "rot"

            if not kda and q_lora:
                b_left[f"{attn}.q_a_proj"] = "rot_b_proj"
                b_right[f"{attn}.q_b_proj"] = "rot_b_proj"
                if has_indexer:
                    b_right[f"{attn}.indexer.wq_b"] = "rot_b_proj"
            if not kda and kv_lora:
                kv_left[f"{attn}.kv_a_proj_with_mqa"] = "rot_kv_block"
                kv_right[f"{attn}.kv_b_proj"] = "rot_kv"

        pairs.append((hidden_left, hidden_right))
        if b_left or b_right:
            pairs.append((b_left, b_right))
        if kv_left or kv_right:
            pairs.append((kv_left, kv_right))
        if latent_left or latent_right:
            pairs.append((latent_left, latent_right))
        return pairs, meta

    def build_linear_pairs(self, cfg):
        linear = cfg.get("linear_attn_config") or {}
        pairs = []
        for i in range(cfg["num_hidden_layers"]):
            if i + 1 not in linear.get("kda_layers", []):
                continue
            attn = f"language_model.model.layers.{i}.self_attn"
            pairs.append((f"{attn}.f_a_proj", f"{attn}.f_b_proj"))
            if not linear.get("use_full_rank_gate"):
                pairs.append((f"{attn}.g_a_proj", f"{attn}.g_b_proj"))
        return pairs

    def build_ov_pairs(self, cfg):
        if not all(cfg.get(k) for k in ("num_attention_heads", "qk_nope_head_dim", "v_head_dim")):
            return []
        kda = (cfg.get("linear_attn_config") or {}).get("kda_layers", [])
        return [{"source": f"language_model.model.layers.{i}.self_attn.kv_b_proj",
                 "target": f"language_model.model.layers.{i}.self_attn.o_proj",
                 "heads": cfg["num_attention_heads"], "key_dim": cfg["qk_nope_head_dim"],
                 "value_dim": cfg["v_head_dim"],
                 "num_key_value_heads": cfg.get("num_key_value_heads", cfg["num_attention_heads"]),
                 "group_method": "max"}
                for i in range(cfg["num_hidden_layers"]) if i + 1 not in kda]
