# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Small, model-independent parity checks for the shared Flex graph/quantizer.

These tests intentionally compare the intermediate deployment contract instead
of relying on a task score.  They run on CPU and do not require a model
checkpoint.
"""

from pathlib import Path

import torch
import yaml

from preprocess.adapters.base import ModelAdapter
from preprocess.adapters.kimi_k31_pro import KimiK31ProAdapter
from preprocess.adapters.qwen3_8_flash_next import Qwen38FlashNextAdapter
from preprocess.adapters.deepseek_v3 import DeepSeekV3Adapter
from preprocess.fused_RTN.rtn import dequant_slimquant, ssz_channelwise
from preprocess.fused_RTN.stores import DeviceWeightStore
from preprocess.quantization import QuantSpec, quantize_int8_sym
from preprocess.transforms.base import PreprocessContext
from preprocess.transforms.flex_awq_ssz import FlexAwqSszTransform
from preprocess.transforms.search import search_scales
from preprocess.transforms.subgraph import resolve_subgraphs


class _GraphAdapter(ModelAdapter):
    name = "graph-test"

    def build_ln_fuse_map(self, cfg, num_layers=None):
        return {"norm": ["norm_fc"]}

    def build_rotate_pairs(self, cfg, **kwargs):
        return [], {}

    def build_linear_pairs(self, cfg):
        return [("linear1", "linear2")]

    def build_ov_pairs(self, cfg):
        return [{"source": "kv", "target": "o", "heads": 2,
                 "key_dim": 2, "value_dim": 3, "num_key_value_heads": 1,
                 "group_method": "max"}]

    def resolve_up_down(self, name):
        return "down" if name == "up" else None


def _ctx(recipe):
    return PreprocessContext(
        model_dir="", config={}, recipe=recipe, device=torch.device("cpu"),
        adapter=_GraphAdapter(),
    )


def test_ssz_quant_spec_and_pack_share_codes_and_storage_scale():
    torch.manual_seed(1)
    weight = torch.randn(7, 16, dtype=torch.float32)
    spec = QuantSpec(4, True, weight_method="ssz", ssz_step=3)
    codes, scale = ssz_channelwise(weight, 4, step=3, round_scale_bf16=True)
    packed = spec.pack(weight)
    assert torch.equal(packed["weight_scale"] * 16, scale)
    recovered = dequant_slimquant(packed["weight"], packed["weight_scale"], 4)
    expected = codes.float() * scale
    torch.testing.assert_close(recovered.float(), expected, rtol=0, atol=2e-2)
    torch.testing.assert_close(spec.weight(weight), expected, rtol=0, atol=0)


def test_int8_qdq_uses_symmetric_modelslim_range():
    x = torch.tensor([[-2.0, 0.0, 2.0, 1.0]])
    result = quantize_int8_sym(x)
    assert result.shape == x.shape
    assert result.abs().max().item() <= 2.0
    assert torch.isfinite(result).all()


def test_search_supports_distinct_candidate_and_result_statistics():
    torch.manual_seed(2)
    act = torch.randn(64, 4)
    weight = torch.randn(8, 4)
    result = search_scales(
        act,
        [(weight, QuantSpec(4, False, weight_method="ssz", ssz_step=2))],
        awq=True,
        search_step=0.5,
        candidate_statistic="abs_max",
        result_statistic="abs_mean",
        max_tokens=0,
    )
    expected = act.abs().mean(0).pow(result.alpha)
    torch.testing.assert_close(result.scales, expected.clamp(min=1e-5), rtol=1e-5, atol=1e-6)


def test_kimi_awq_uses_full_mean_and_preserves_identity_on_ties():
    from preprocess.calib import ActivationCache

    torch.manual_seed(42)
    samples = torch.randn(24, 16)
    mean = torch.linspace(0.01, 0.8, 16)
    weight = torch.randn(32, 16).bfloat16()
    ctx = _ctx({})
    ctx.adapter = KimiK31ProAdapter()
    ctx.act_stats = ActivationCache({"down": samples}, statistics={"down": {"abs_mean": mean, "count": 96}})
    cfg = dict(use_calib_acts=True, scale_statistic="abs_mean", search_step=0.1)
    transform = FlexAwqSszTransform()
    actual = transform._search(ctx, cfg, "down", weight)
    expected = search_scales(samples, [(weight, QuantSpec(4))], awq=True,
                             statistic="abs_mean", act_max=mean, keep_first_minimum=True)
    assert actual.alpha == expected.alpha and actual.error == expected.error
    torch.testing.assert_close(actual.scales, expected.scales, rtol=0, atol=0)
    tied = transform._search(ctx, cfg, "down", torch.zeros_like(weight))
    assert tied.alpha == 0 and torch.equal(tied.scales, torch.ones_like(mean))


def test_resolver_produces_one_common_contract_for_five_subgraphs():
    tensors = {
        "norm.weight": torch.ones(4), "norm_fc.weight": torch.randn(6, 4),
        "linear1.weight": torch.randn(4, 4), "linear2.weight": torch.randn(4, 4),
        "up.weight": torch.randn(4, 4), "down.weight": torch.randn(4, 4),
        "kv.weight": torch.randn(10, 4), "o.weight": torch.randn(4, 6),
        "nf.weight": torch.randn(4, 4),
    }
    store = DeviceWeightStore(tensors)
    ctx = _ctx({"flex_smooth_quant": {
        "include": ["*"],
        "enable_subgraph_type": ["norm-linear", "linear-linear", "up-down", "ov", "non-fusion"],
        "nonfusion_include": ["nf"],
    }})
    graphs = resolve_subgraphs(store, ctx, ctx.recipe["flex_smooth_quant"])
    assert {g.kind for g in graphs} == {"norm-linear", "linear-linear", "up-down", "ov", "non-fusion"}
    assert all(g.modules for g in graphs)


def test_kimi_adapter_exposes_global_quarot_map():
    adapter = KimiK31ProAdapter()
    cfg = {
        "num_hidden_layers": 2, "hidden_size": 8,
        "q_lora_rank": 8, "kv_lora_rank": 8, "qk_rope_head_dim": 4,
        "num_experts": 2, "first_k_dense_replace": 1,
        "linear_attn_config": {"kda_layers": [1]},
        "dsa_config": {"index_topk": 4, "dsa_layers": [2]},
        "routed_expert_hidden_size": 8,
    }
    pairs, meta = adapter.build_rotate_pairs(cfg, block_size=4)
    names = {name for left, right in pairs for name in (*left.keys(), *right.keys())}
    assert "language_model.model.embed_tokens" in names
    assert "language_model.lm_head" in names
    assert "language_model.model.layers.1.self_attn.indexer.wq_b" in names
    assert "rot_latent" in meta


def test_qwen_smooth_map_keeps_hyper_connection_groups_separate_from_quarot():
    cfg = {
        "num_hidden_layers": 1,
        "hidden_size": 8,
        "full_attention_interval": 1,
    }
    adapter = Qwen38FlashNextAdapter()
    assert "mtp.pre_fc_norm_embedding" in adapter.build_ln_fuse_map(cfg)
    smooth = adapter.build_norm_linear_map(cfg)
    assert "model.language_model.layers.0.attn_hyper_connection.hc_norm" in smooth
    assert smooth["model.language_model.layers.0.attn_hyper_connection.hc_norm"]


def test_mla_default_norm_and_explicit_kimi_ov_are_exclusive():
    cfg = {
        "num_hidden_layers": 1,
        "hidden_size": 8,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "qk_nope_head_dim": 2,
        "v_head_dim": 2,
    }
    prefix = "model.layers.0.self_attn"
    assert DeepSeekV3Adapter().resolve_norm_linear(f"{prefix}.kv_b_proj", cfg) == (
        f"{prefix}.kv_a_layernorm", [f"{prefix}.kv_b_proj"])
    recipe_path = Path(__file__).resolve().parents[1] / "recipes" / "kimi_k31_pro.yaml"
    recipe = yaml.safe_load(recipe_path.read_text())
    ctx = PreprocessContext(model_dir="", config=cfg, recipe=recipe,
                            device=torch.device("cpu"), adapter=KimiK31ProAdapter())
    attn = f"language_model.{prefix}"
    store = DeviceWeightStore({f"{attn}.{leaf}.weight": torch.ones(1)
                               for leaf in ("kv_a_layernorm", "kv_b_proj", "o_proj")})
    smooth = recipe["flex_smooth_quant"]
    graph, = resolve_subgraphs(store, ctx, smooth)
    assert graph.kind == "norm-linear"
    assert graph.modules == (f"{attn}.kv_a_layernorm", f"{attn}.kv_b_proj")
    graph, = resolve_subgraphs(store, ctx, dict(smooth, enable_subgraph_type=["norm-linear", "ov"]))
    assert graph.kind == "ov" and graph.metadata["group_method"] == "max"
    assert graph.modules == (f"{attn}.kv_b_proj", f"{attn}.o_proj")
