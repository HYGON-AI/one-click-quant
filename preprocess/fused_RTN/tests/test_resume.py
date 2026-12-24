# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Interrupt the actual packer during a layer and during finalization."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import yaml
from safetensors.torch import load_file, save_file

from preprocess.adapters import get_adapter
from preprocess.fused_RTN import finalize, quant_loop, resume
from preprocess.fused_RTN.cli import build_parser


def read_pack(path):
    index = json.loads((path / "model.safetensors.index.json").read_text())["weight_map"]
    return {k: t for f in set(index.values()) for k, t in load_file(path / f).items()}


class ResumeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.src = self.root / "source"
        self.out = self.root / "resumed"
        self.src.mkdir()
        (self.src / "config.json").write_text(json.dumps({
            "model_type": "kimi_k31",
            "text_config": {"num_hidden_layers": 2, "num_experts": 2},
        }))
        self.recipe = self.root / "flex.yaml"
        self.recipe.write_text("""adapter: kimi_k31_pro
transforms: [quarot, flex_awq_ssz]
flex_awq_ssz:
  include: ['language_model.model.layers.*.block_sparse_moe.experts.*.w3']
  search_step: 0.5
  ssz_step: 2
""")
        torch.manual_seed(42)
        weights = {"language_model.lm_head.weight": torch.randn(32, 32).bfloat16()}
        for layer in range(2):
            prefix = f"language_model.model.layers.{layer}"
            for leaf in ("g_proj", "q_proj"):
                weights[f"{prefix}.self_attn.{leaf}.weight"] = torch.randn(32, 32).bfloat16()
            for expert in range(2):
                for w in ("w1", "w2", "w3"):
                    base = f"{prefix}.block_sparse_moe.experts.{expert}.{w}"
                    weights[base + ".weight_packed"] = torch.randint(256, (32, 16), dtype=torch.uint8)
                    weights[base + ".weight_scale"] = torch.full((32, 1), 127, dtype=torch.uint8)
        save_file(weights, self.src / "model.safetensors")
        env = patch.dict(os.environ, {"KIMI_K31_CODE_DIR": str(self.src)})
        no_cuda = patch("torch.cuda.is_available", return_value=False)
        no_cuda.start()
        self.addCleanup(no_cuda.stop)
        env.start()
        self.addCleanup(env.stop)

    def run_pack(self, out, *extra):
        args = build_parser().parse_args([
            "--model", str(self.src), "--save-dir", str(out),
            "--preprocess-recipe", str(self.recipe), "--no-quarot", "--device", "cpu",
            "--ignore", r"re:.*\.g_proj$", "--force_int8", r"re:.*\.q_proj$", *extra,
        ])
        quant_loop.run_fused(args)

    def test_replay_skips_committed_work_and_matches_clean_run(self):
        clean = self.root / "clean"
        self.run_pack(clean)
        commit = resume.RankProgress.commit

        def interrupt(progress, bucket):
            if bucket == 1:
                progress.writer.flush()
                raise InterruptedError("after flush before commit")
            commit(progress, bucket)

        with patch.object(resume.RankProgress, "commit", interrupt):
            with self.assertRaisesRegex(ValueError, "after flush"):
                self.run_pack(self.out, "--resume")
        rank = self.out / "rank_0"
        self.assertEqual(json.loads((rank / "progress.json").read_text())["done"], ["globals", 0])
        (rank / "shard-00004.safetensors.tmp").write_bytes(b"partial")
        with self.assertRaisesRegex(ValueError, "incompatible"):
            self.run_pack(self.out, "--resume", "--no-round-scale-bf16")
        with patch.object(quant_loop, "run_layer", wraps=quant_loop.run_layer) as run, \
             patch.object(quant_loop, "write_globals", side_effect=AssertionError), \
             patch.object(finalize, "write_index", side_effect=InterruptedError("after merge")):
            with self.assertRaisesRegex(ValueError, "after merge"):
                self.run_pack(self.out, "--resume")
            self.assertEqual([c.kwargs["block_idx"] for c in run.call_args_list], [1])
        self.assertFalse(list(rank.glob("*.tmp")))
        with patch.object(quant_loop, "run_layer", side_effect=AssertionError):
            self.run_pack(self.out, "--resume")
            self.run_pack(self.out, "--resume")
        self.assertFalse(rank.exists())
        manifest = json.loads((self.out / "fused_rtn_manifest.json").read_text())
        self.assertEqual(manifest["transforms"], ["flex_awq_ssz"])
        self.assertEqual(manifest["layer_bits"], {"4": 12, "8": 2})
        reference, recovered = read_pack(clean), read_pack(self.out)
        self.assertEqual(reference.keys(), recovered.keys())
        for key, tensor in reference.items():
            torch.testing.assert_close(tensor, recovered[key], rtol=0, atol=0)

    def test_foreign_directory_and_duplicate_writer_are_rejected(self):
        self.out.mkdir()
        foreign = self.out / "foreign"
        foreign.touch()
        with self.assertRaisesRegex(ValueError, "non-empty"):
            self.run_pack(self.out, "--resume")
        self.assertTrue(foreign.exists())
        with resume.output_lock(self.out):
            with self.assertRaisesRegex(RuntimeError, "another pack"):
                self.run_pack(self.out, "--resume")

    def test_real_activation_coverage_rejects_all_proxy_and_survives_resume(self):
        recipe = yaml.safe_load(self.recipe.read_text())
        recipe["flex_awq_ssz"].update(use_calib_acts=True, calib_missing="proxy")
        self.recipe.write_text(yaml.safe_dump(recipe))
        acts = self.root / "acts.pt"
        torch.save({"unrelated": torch.ones(8, 32)}, acts)
        with self.assertRaisesRegex(ValueError, "no real activation samples matched"):
            self.run_pack(self.root / "all_proxy", "--act-stats", str(acts))

        torch.save({
            "language_model.model.layers.0.block_sparse_moe.experts.0.w2": torch.ones(8, 32),
        }, acts)
        commit = resume.RankProgress.commit

        def interrupt(progress, bucket, **kwargs):
            if bucket == 1:
                raise InterruptedError("after first real-acts layer")
            return commit(progress, bucket, **kwargs)

        with patch.object(resume.RankProgress, "commit", interrupt):
            with self.assertRaisesRegex(ValueError, "after first real-acts layer"):
                self.run_pack(self.out, "--resume", "--act-stats", str(acts))
        progress = json.loads((self.out / "rank_0" / "progress.json").read_text())
        self.assertGreater(progress["calibration_coverage"]["flex_awq_ssz"]["hits"], 0)
        self.run_pack(self.out, "--resume", "--act-stats", str(acts))
        self.assertTrue((self.out / "model.safetensors.index.json").is_file())

    def test_kimi_ssz_keeps_int4_codes_when_rounding_scale(self):
        from preprocess.fused_RTN.models.config import load_checkpoint_config
        from preprocess.fused_RTN.models.registry import resolve_checkpoint_adapter
        from preprocess.fused_RTN.replay import RTNBackend
        from preprocess.fused_RTN.rtn import pack_int4_nibbles, ssz_channelwise
        from preprocess.fused_RTN.targets import build_quant_plan
        from preprocess.quantization import plan_specs

        quant_loop.ensure_moe_quant_on_path()
        adapter = resolve_checkpoint_adapter(load_checkpoint_config(self.src), model_dir=self.src)
        expert = "language_model.model.layers.1.block_sparse_moe.experts.0.w1"
        dense = "language_model.model.layers.0.self_attn.q_proj"
        plan = build_quant_plan(
            [expert, dense], mq_adapter=adapter, user_ignore=[], force_int8=[dense],
            weight_methods={4: "ssz", 8: "rtn"},
        )
        specs = plan_specs(plan, round_scale_bf16=True)
        self.assertFalse(specs[dense].ssz_keep_codes)
        weight = torch.randn(128, 128).bfloat16()
        codes, scale = ssz_channelwise(weight, 4, round_scale_bf16=False, keep_codes=True)
        rounded = scale.bfloat16().float()
        self.assertFalse(torch.equal(codes, ssz_channelwise(weight, 4)[0]))
        packed = specs[expert].pack(weight)
        self.assertTrue(torch.equal(packed["weight"], pack_int4_nibbles(codes)))
        self.assertTrue(torch.equal(packed["weight_scale"] * 16, rounded))
        self.assertTrue(torch.equal(specs[expert].weight(weight), codes.float() * rounded))

        layer = torch.nn.Sequential(torch.nn.Linear(128, 128, bias=False)).bfloat16()
        with torch.no_grad():
            layer[0].weight.copy_(weight)
        inputs = torch.randn(3, 128).bfloat16()
        expected = (specs[expert].activation(inputs) @ (codes.float() * rounded).T).bfloat16()
        with RTNBackend({"layer.0": specs[expert]}, chunk_rows=29).execution(layer, "layer"):
            self.assertTrue(torch.equal(layer(inputs), expected))
            self.assertTrue(torch.equal(layer(inputs), expected))
        self.assertTrue(torch.equal(layer[0].weight, weight))

        # The first update improves MSE by less than 1e-10. The next one
        # changes the fourth code from 1 to 2 in the reference quantizer.
        tiny = torch.tensor([[64, 22, 42, 13, 25, 14, 23, 3]], dtype=torch.bfloat16) * 2**-20
        codes, scale = specs[expert].ssz_codes_and_scale(tiny)
        expected = torch.tensor([[7, 3, 5, 2, 3, 2, 3, 0]], dtype=torch.int8)
        self.assertTrue(torch.equal(codes, expected))
        expected_scale = torch.tensor([[922 / 109 * 2**-20]]).bfloat16().float()
        self.assertTrue(torch.equal(scale, expected_scale))
        packed = specs[expert].pack(tiny)
        self.assertTrue(torch.equal(packed["weight"], pack_int4_nibbles(expected)))
        self.assertTrue(torch.equal(packed["weight_scale"] * 16, expected_scale))

    def test_norm_groups(self):
        adapter = get_adapter("kimi_k31_pro")
        cfg = {"num_hidden_layers": 2, "latent_moe_use_norm": True,
               "num_experts": 896, "hidden_size": 7168, "routed_expert_hidden_size": 3584,
               "linear_attn_config": {"kda_layers": [1], "use_full_rank_gate": True},
               "dsa_config": {"dsa_layers": [2], "index_topk": 128}, "mla_use_output_gate": True}
        groups = adapter.build_ln_fuse_map(cfg)
        p0 = "language_model.model.layers.0"
        p1 = "language_model.model.layers.1"
        self.assertIn(f"{p0}.self_attn.g_proj", groups[f"{p0}.input_layernorm"])
        self.assertIn(f"{p1}.self_attn.indexer.wk", groups[f"{p1}.input_layernorm"])
        self.assertIn(f"{p1}.self_attn.kv_b_proj",
                      groups[f"{p1}.self_attn.kv_a_layernorm"])
        self.assertEqual(adapter.resolve_norm_linear(f"{p1}.self_attn.kv_b_proj", cfg),
                         (f"{p1}.self_attn.kv_a_layernorm", [f"{p1}.self_attn.kv_b_proj"]))
        moe = f"{p1}.block_sparse_moe"
        self.assertEqual(groups[f"{p1}.post_attention_layernorm"], [
            f"{moe}.gate", f"{moe}.shared_experts.gate_proj",
            f"{moe}.shared_experts.up_proj", f"{moe}.routed_expert_down_proj",
        ])
        self.assertEqual(groups[f"{moe}.routed_expert_norm"], [f"{moe}.routed_expert_up_proj"])
