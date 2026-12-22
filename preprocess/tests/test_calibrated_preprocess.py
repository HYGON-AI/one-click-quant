# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Numerical regressions for calibration, compensation and final quantizer parity."""

import copy
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
import yaml

from preprocess.adapters.base import ModelAdapter
from preprocess.adapters.kimi_k31_pro import KimiK31ProAdapter
from preprocess.calib import load_act_stats, select_activations
from preprocess.collect_acts import ActivationCollector, collect_inputs, collect_stages
from preprocess.fused_RTN.rtn import pack_slimquant_rtn, rtn_channelwise
from preprocess.fused_RTN.stores import DeviceWeightStore
from preprocess.quantization import QuantSpec
from preprocess.quality import QualityGate, compare_outputs, evaluate_models
from preprocess.transforms.absorb import absorb_norm_linear, make_scales_from_alpha_beta
from preprocess.transforms.base import PreprocessContext
from preprocess.transforms.flex_smooth import FlexSmoothTransform
from preprocess.transforms.hadamard import QuaRotMode, create_rot
from preprocess.transforms.quarot import QuaRotTransform
from preprocess.transforms.search import SearchResult, search_scales


class TinyAdapter(ModelAdapter):
    name = "tiny"

    def build_ln_fuse_map(self, cfg, num_layers=None):
        return {"norm": ["up", "gate"]}

    def build_rotate_pairs(self, cfg, **kwargs):
        return [], {}

    def resolve_up_down(self, up):
        return "down" if up == "up" else None


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = torch.nn.RMSNorm(8)
        self.up = torch.nn.Linear(8, 16, bias=False)
        self.gate = torch.nn.Linear(8, 16, bias=False)
        self.down = torch.nn.Linear(16, 8, bias=False)

    def forward(self, x):
        h = self.norm(x)
        return self.down(self.up(h) * torch.nn.functional.silu(self.gate(h)))


def context(adapter=None, recipe=None, **kwargs):
    return PreprocessContext(model_dir="", config={}, recipe=recipe or {},
                             adapter=adapter or TinyAdapter(), device=torch.device("cpu"), **kwargs)


class CalibratedPreprocessTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(123)

    def test_overlapping_paths_are_rejected_before_any_cleanup(self):
        from preprocess.io import WeightStore
        from preprocess.pipeline import run_preprocess, run_preprocess_multiprocess

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "output"
            src = out / ".preprocess_shards" / "source"
            src.mkdir(parents=True)
            marker = src / "model.safetensors.index.json"
            marker.write_text('{"weight_map": {}}')
            alias = root / "alias"
            alias.symlink_to(out, target_is_directory=True)
            store = WeightStore(src)
            for target in (src, out, src / "nested", alias):
                with self.subTest(target=target):
                    with self.assertRaisesRegex(ValueError, "must not overlap"):
                        run_preprocess(src, target)
                    with self.assertRaisesRegex(ValueError, "must not overlap"):
                        run_preprocess_multiprocess(src, target, gpus=2)
                    with self.assertRaisesRegex(ValueError, "must not overlap"):
                        store.commit_inplace_and_move(target)
                    self.assertTrue(marker.is_file())
                    self.assertFalse((src / "nested").exists())

    def test_staging_keeps_original_activation_cache_identity(self):
        from preprocess import pipeline
        from preprocess.calib import ActivationCache, checkpoint_fingerprint

        class CheckActivation:
            def apply(self, store, ctx):
                _, source = select_activations(ctx, ["up"], ctx.recipe["flex_awq_ssz"], None)
                ctx.extras["quality_records"] = [{"transform": "flex_awq_ssz", "source": source}]

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src, stage, out = root / "model", root / "out.bf16_staging", root / "out"
            src.mkdir()
            stage.mkdir()
            (src / "config.json").write_text('{"model_type":"kimi_k31"}')
            (stage / "config.json").write_text('{"model_type":"kimi_k31","dtype":"bfloat16"}')
            (stage / "model.safetensors.index.json").write_text('{"weight_map": {}}')
            cache = ActivationCache({"up": torch.ones(8, 32)}, metadata={
                "kind": "input_samples", "transforms": [],
                "provenance": {"source_fingerprint": checkpoint_fingerprint(src)},
            })
            options = dict(act_stats=cache, transforms=["flex_awq_ssz"])
            with patch.object(pipeline, "_maybe_unpack_kimi_mxfp4", return_value=str(stage)), \
                 patch.dict(pipeline.TRANSFORM_REGISTRY, {"flex_awq_ssz": CheckActivation}):
                pipeline.run_preprocess(src, out, **options)
                marker = json.loads((out / "PREPROCESS_DONE.json").read_text())
                self.assertEqual(marker["source"], str(src.resolve()))
                worker = pipeline.run_preprocess(
                    stage, out, source_model_dir=str(src), finalize=False, **options)
                self.assertEqual(worker.calibration_coverage["flex_awq_ssz"]["hits"], 1)
                (src / "config.json").write_text('{"model_type":"kimi_k31","revision":2}')
                with self.assertRaisesRegex(ValueError, "different checkpoint revision"):
                    pipeline.run_preprocess(src, out, **options)

    def test_real_activation_recipe_requires_an_explicit_source(self):
        from preprocess.calib import (
            calibration_coverage, has_activation_samples, require_calibration_source,
            require_real_calibration_coverage, validate_act_stats_source,
        )
        from preprocess.fused_RTN.cli import build_parser
        from preprocess.fused_RTN.quant_loop import run_fused
        from preprocess.pipeline import _is_verified_staging, run_preprocess, run_preprocess_multiprocess

        self.assertFalse(has_activation_samples({}))
        self.assertFalse(has_activation_samples({"empty": torch.empty(0, 8)}))
        self.assertTrue(has_activation_samples({"sample": torch.ones(1, 8)}))
        require_calibration_source(
            {"flex_smooth_quant": {"use_calib_acts": False}}, ["flex_smooth_quant"],
            has_source=False, source_options="--act-stats",
        )
        recipe_cfg = {"flex_awq_ssz": {"use_calib_acts": True}}
        misses = [{"transform": "flex_awq_ssz", "source": "weight_proxy_fallback"}]
        coverage = calibration_coverage(misses, recipe_cfg, ["flex_awq_ssz"])
        with self.assertRaisesRegex(ValueError, "no real activation samples matched"):
            require_real_calibration_coverage(coverage)
        hits = [{"transform": "flex_awq_ssz", "source": "activation_samples"}]
        require_real_calibration_coverage(calibration_coverage(misses + hits, recipe_cfg, ["flex_awq_ssz"]))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = root / "source"
            recipe = Path(__file__).resolve().parents[1] / "recipes" / "kimi_k31_pro.yaml"
            self.assertFalse(_is_verified_staging(str(root / "original.bf16_staging"),
                                                   str(root / "original.bf16_staging"), str(root / "out")))
            staging = root / "out.bf16_staging"
            staging.mkdir()
            (staging / "UNPACK_MXFP4_DONE.json").write_text(json.dumps({
                "status": "ok", "source": str(model),
            }))
            self.assertTrue(_is_verified_staging(str(staging), str(model), str(root / "out")))
            with self.assertRaisesRegex(ValueError, "valid unpack marker"):
                _is_verified_staging(str(staging), str(root / "different-source"), str(root / "out"))
            with self.assertRaisesRegex(ValueError, "unexpected preprocess staging"):
                _is_verified_staging(str(staging), str(model), str(root / "other"))
            with self.assertRaisesRegex(ValueError, "--act-stats.*non-real-activation"):
                run_preprocess(model, root / "two-stage")
            with patch("torch.cuda.is_available", return_value=True), \
                 patch("torch.cuda.device_count", return_value=2):
                with self.assertRaisesRegex(ValueError, "--act-stats.*non-real-activation"):
                    run_preprocess_multiprocess(model, root / "two-stage-multi", gpus=2)
                with self.assertRaisesRegex(FileNotFoundError, "act-stats"):
                    run_preprocess_multiprocess(
                        model, root / "missing-cache-out", gpus=2,
                        act_stats_path=root / "missing.pt",
                    )
                bad_cache = root / "bad.pt"
                bad_cache.write_bytes(b"not a torch cache")
                one_stage = root / "one_stage.yaml"
                one_stage.write_text(
                    "adapter: kimi_k31_pro\ntransforms: [flex_awq_ssz]\n"
                    "flex_awq_ssz:\n  use_calib_acts: true\n"
                )
                one_stage_cfg = yaml.safe_load(one_stage.read_text())
                with self.assertRaisesRegex(ValueError, "invalid activation cache"):
                    run_preprocess_multiprocess(
                        model, root / "bad-cache-out", gpus=2,
                        recipe_path=one_stage, act_stats_path=bad_cache,
                    )
                valid_cache = root / "valid.pt"
                torch.save({"sample": torch.ones(8, 32)}, valid_cache)
                validate_act_stats_source(valid_cache, one_stage_cfg, ["flex_awq_ssz"])
                staged_cache = root / "staged"
                staged_cache.mkdir()
                for stage, prior in (("source", []), ("flex_awq_ssz", ["flex_awq_ssz"])):
                    torch.save({
                        "format": "preprocess-activations-v1",
                        "metadata": {"kind": "input_samples", "transforms": prior},
                        "samples": {"sample": torch.ones(8, 32)},
                        "statistics": {},
                    }, staged_cache / f"{stage}.pt")
                validate_act_stats_source(
                    staged_cache, yaml.safe_load(recipe.read_text()),
                    ["flex_awq_ssz", "flex_smooth_quant"],
                )
                local_only = root / "local_only" / "layer-0"
                local_only.mkdir(parents=True)
                torch.save({"sample": torch.ones(8, 32)}, local_only / "source.pt")
                with self.assertRaisesRegex(FileNotFoundError, "two-stage preprocess needs"):
                    validate_act_stats_source(
                        local_only.parent, one_stage_cfg, ["flex_awq_ssz"],
                    )
            ns = build_parser().parse_args([
                "--model", str(model), "--save-dir", str(root / "fused"),
                "--preprocess-recipe", str(recipe),
            ])
            with self.assertRaisesRegex(ValueError, "--calib-data or --act-stats.*non-real-activation"):
                run_fused(ns)
            self.assertFalse((root / "two-stage").exists())
            self.assertFalse((root / "two-stage-multi").exists())
            self.assertFalse((root / "missing-cache-out").exists())
            self.assertFalse((root / "bad-cache-out").exists())
            self.assertFalse((root / "fused").exists())

    def test_final_quantizer_parity_for_int4_int8_and_bf16_scales(self):
        w = torch.randn(9, 32).bfloat16()
        for bits in (4, 8):
            for rounded in (False, True):
                spec = QuantSpec(bits, rounded)
                codes, scales = rtn_channelwise(w, bits, round_scale_bf16=rounded)
                packed = pack_slimquant_rtn(w, bits, round_scale_bf16=rounded)
                torch.testing.assert_close(spec.weight(w), codes.float() * scales, atol=0, rtol=0)
                torch.testing.assert_close(packed["weight_scale"], scales / (16 if bits == 4 else 1), atol=0, rtol=0)
        torch.testing.assert_close(QuantSpec(None).weight(w), w.float(), atol=0, rtol=0)

    def test_search_keeps_full_statistics_and_does_not_modify_rng(self):
        a = torch.randn(3000, 8)
        a[1234, 2] = 1000
        w = torch.randn(16, 8)
        state = torch.random.get_rng_state()
        result = search_scales(a, [(w, QuantSpec(4))], max_tokens=32, search_step=0.5)
        torch.testing.assert_close(torch.random.get_rng_state(), state)
        expected = make_scales_from_alpha_beta(a.abs().amax(0), w.abs().amax(0), result.alpha, result.beta)
        torch.testing.assert_close(result.scales, expected)
        self.assertLessEqual(result.error, result.baseline)
        again = search_scales(a, [(w, QuantSpec(4))], max_tokens=32, search_step=0.5)
        torch.testing.assert_close(result.scales, again.scales, rtol=0, atol=0)

    def test_dsa_all_consumers_receive_identical_compensation(self):
        prefix = "language_model.model.layers.0.self_attn"
        norm, qb, index = [prefix + suffix for suffix in (".q_a_layernorm", ".q_b_proj", ".indexer.wq_b")]
        tensors = {norm + ".weight": torch.randn(8), qb + ".weight": torch.randn(5, 8),
                   index + ".weight": torch.randn(3, 8)}
        original = {k: v.clone() for k, v in tensors.items()}
        store = DeviceWeightStore(tensors)
        cfg = {"num_hidden_layers": 1, "dsa_config": {"index_topk": 4, "dsa_layers": [1]}}
        ctx = context(KimiK31ProAdapter(), {"flex_smooth_quant": {"include": [norm]}})
        ctx.config = cfg
        scale = torch.arange(1, 9).float()
        result = SearchResult(scale, 1, 0, 0, 1)
        with patch("preprocess.transforms.flex_smooth.search_scales", return_value=result):
            FlexSmoothTransform().apply(store, ctx)
        x = torch.randn(11, 8)
        for consumer in (qb, index):
            before = (x * original[norm + ".weight"]) @ original[consumer + ".weight"].T
            after = (x * store.get(norm + ".weight")) @ store.get(consumer + ".weight").T
            torch.testing.assert_close(before, after)

    def test_invalid_group_fails_before_mutation(self):
        tensors = {"norm.weight": torch.ones(8), "up.weight": torch.randn(16, 8),
                   "gate.weight": torch.randn(16, 7)}
        original = {k: v.clone() for k, v in tensors.items()}
        for operation in ("smooth", "quarot"):
            store = DeviceWeightStore({k: v.clone() for k, v in tensors.items()})
            with self.assertRaises(ValueError):
                if operation == "smooth":
                    absorb_norm_linear(store, "norm", ["up", "gate"], torch.full((8,), 2.0))
                else:
                    QuaRotTransform()._fuse_layernorms(store, TinyAdapter(), {}, 1, context())
            for key in original:
                torch.testing.assert_close(store.get(key), original[key], rtol=0, atol=0)

    def test_collector_bounds_memory_preserves_full_stats_and_filters_padding(self):
        model = TinyModel().train()
        x = torch.randn(2, 20, 8)
        x[0, 0, 0] = 999
        mask = torch.ones(2, 20, dtype=torch.bool)
        mask[0, 0] = False
        collector = ActivationCollector(max_tokens=3, max_bytes=3 * 8 * 4)
        collect_inputs(model, [{"x": x, "attention_mask": mask}], collector, include=["up"],
                       forward=lambda m, b: m(b["x"]))
        self.assertTrue(model.training)
        self.assertEqual(len(collector.handles), 0)
        self.assertEqual(collector.statistics["up"]["count"], 39)
        self.assertLessEqual(sum(t.numel() * 4 for t in collector.samples.values()), 96)
        expected = model.norm(x)[mask].abs().amax(0)
        torch.testing.assert_close(collector.statistics["up"]["abs_max"], expected)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "source.pt"
            collector.save(path)
            cache = load_act_stats(path)
            ctx = context(act_stats=cache)
            act, source = select_activations(ctx, ["up"], {"use_calib_acts": True}, lambda: None)
            self.assertEqual(source, "activation_samples")
            torch.testing.assert_close(ctx.extras["activation_statistic"], expected)
            self.assertEqual(len(act), 3)
            with self.assertRaisesRegex(ValueError, "missing"):
                select_activations(ctx, ["unvisited"], {"use_calib_acts": True}, lambda: None)
            ctx.extras["applied_transforms"] = ["quarot"]
            with self.assertRaisesRegex(ValueError, "stage"):
                select_activations(ctx, ["up"], {"use_calib_acts": True}, lambda: None)

    def test_real_staged_calibration_preserves_float_model_and_catches_drift(self):
        from preprocess.calib import checkpoint_fingerprint
        model = TinyModel().eval()
        reference = copy.deepcopy(model)
        batches = [{"x": torch.randn(2, 12, 8)} for _ in range(2)]
        recipe = {"transforms": ["flex_awq_ssz", "flex_smooth_quant"],
                  "flex_awq_ssz": {"include": ["up"], "search_step": 0.5},
                  "flex_smooth_quant": {"include": ["up"], "search_step": 0.5}}
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / "checkpoint"
            checkpoint.mkdir()
            (checkpoint / "config.json").write_text("{}")
            records = collect_stages(
                model, batches, recipe, TinyAdapter(), tmp, max_tokens=16,
                source_model=checkpoint,
                provenance={"source_fingerprint": checkpoint_fingerprint(checkpoint)},
            )
            self.assertEqual(len(records), 2)
            self.assertTrue((Path(tmp) / "source.pt").is_file())
            self.assertTrue((Path(tmp) / "flex_awq_ssz.pt").is_file())
            results = evaluate_models(reference, model, batches, gate=QualityGate(1e-5, 1e-5, 1.0))
            self.assertEqual(len(results), 2)
            with torch.no_grad():
                model.down.weight.add_(1)
            with self.assertRaisesRegex(ValueError, "quality gate"):
                evaluate_models(reference, model, batches, gate=QualityGate(1e-5))

    def test_rotation_dimensions_and_rng_isolation(self):
        state = torch.random.get_rng_state()
        r = create_rot(QuaRotMode.HADAMARD, 32, block_size=8)
        torch.testing.assert_close(r.T @ r, torch.eye(32), atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(torch.random.get_rng_state(), state)
        with self.assertRaises(ValueError):
            create_rot(QuaRotMode.BLOCK_HADAMARD_SHIFTED, 35, block_size=8)

    def test_quality_rejects_nonfinite_and_shape_mismatch(self):
        with self.assertRaises(ValueError):
            compare_outputs(torch.ones(3, 2), torch.ones(2, 3))
        with self.assertRaises(ValueError):
            compare_outputs(torch.ones(3, 2), torch.full((3, 2), float("nan")))

class SubgraphExpansionTests(unittest.TestCase):
    def test_linear_pair_smooth_and_local_rotation_preserve_bias_and_outputs(self):
        class Pairs(TinyAdapter):
            def build_linear_pairs(self, cfg):
                return [("a", "b")]
        torch.manual_seed(22)
        original = {"a.weight": torch.randn(16, 8), "a.bias": torch.randn(16),
                    "b.weight": torch.randn(8, 16), "b.bias": torch.randn(8)}
        x = torch.randn(13, 8)
        def forward(t):
            return ((x @ t["a.weight"].T) + t["a.bias"]) @ t["b.weight"].T + t["b.bias"]
        for algorithm in ("smooth", "quarot"):
            store = DeviceWeightStore({k: v.clone() for k, v in original.items()})
            if algorithm == "smooth":
                recipe = {"flex_smooth_quant": {"include": ["b"], "enable_subgraph_type": ["linear-linear"]}}
                ctx = context(Pairs(), recipe)
                result = SearchResult(torch.arange(1, 17).float(), 1, 0, 0, 1)
                with patch("preprocess.transforms.flex_smooth.search_scales", return_value=result):
                    FlexSmoothTransform().apply(store, ctx)
            else:
                ctx = context(Pairs(), {"quarot": {"local_only": True, "block_size": 8}})
                QuaRotTransform().apply(store, ctx)
            actual = forward({k: store.get(k) for k in original})
            torch.testing.assert_close(actual, forward(original), atol=1e-4, rtol=1e-4)

    def test_mla_value_smoothing_preserves_attention_and_key_projection(self):
        from preprocess.transforms.absorb import absorb_mla_ov
        torch.manual_seed(33)
        h, k, v = 2, 3, 4
        original = {"kv.weight": torch.randn(h * (k + v), 8),
                    "kv.bias": torch.randn(h * (k + v)), "o.weight": torch.randn(8, h * v)}
        x, queries = torch.randn(7, 8), torch.randn(h, 5, k)
        def forward(t):
            kv = (x @ t["kv.weight"].T + t["kv.bias"]).view(7, h, k + v).transpose(0, 1)
            keys, values = kv.split([k, v], dim=-1)
            scores = (queries @ keys.transpose(1, 2)).softmax(-1)
            out = (scores @ values).transpose(0, 1).reshape(5, h * v)
            return keys, out @ t["o.weight"].T
        store = DeviceWeightStore({key: t.clone() for key, t in original.items()})
        absorb_mla_ov(store, "kv", "o", torch.linspace(0.1, 5, h * v), heads=h, key_dim=k, value_dim=v)
        before_keys, before = forward(original)
        after_keys, after = forward({key: store.get(key) for key in original})
        torch.testing.assert_close(before_keys, after_keys, rtol=0, atol=0)
        torch.testing.assert_close(before, after, atol=1e-4, rtol=1e-4)

    def test_block_rotation_matches_dense_for_both_axes_and_fused_experts(self):
        from preprocess.transforms.hadamard import rotate_weight
        r = create_rot(QuaRotMode.HADAMARD, 32, block_size=8)
        for shape in ((32, 32), (2, 32, 32)):
            w = torch.randn(*shape)
            for right in (True, False):
                expected = rotate_weight(w, r, right_rotate=right)
                actual = rotate_weight(w, r, right_rotate=right, block_size=8)
                torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)

    def test_kimi_maps_only_proven_kda_pairs_and_mla_ov(self):
        adapter = KimiK31ProAdapter()
        cfg = {"num_hidden_layers": 2, "linear_attn_config": {"kda_layers": [1]},
               "num_attention_heads": 2, "qk_nope_head_dim": 3, "v_head_dim": 4}
        self.assertEqual(len(adapter.build_linear_pairs(cfg)), 2)
        self.assertEqual(len(adapter.build_ov_pairs(cfg)), 1)
        self.assertIn("layers.1.", adapter.build_ov_pairs(cfg)[0]["source"])
        cfg["linear_attn_config"]["use_full_rank_gate"] = True
        self.assertEqual(len(adapter.build_linear_pairs(cfg)), 1)


if __name__ == "__main__":
    unittest.main()
