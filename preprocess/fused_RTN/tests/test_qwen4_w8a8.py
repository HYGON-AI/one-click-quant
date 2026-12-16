"""CPU checks: python -m unittest discover -s preprocess/fused_RTN/tests -v."""

import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import torch
import yaml
from safetensors.torch import load_file, save_file

from preprocess.adapters.qwen3_8_flash_next import Qwen38FlashNextAdapter
from preprocess.fused_RTN.cli import build_parser
from preprocess.fused_RTN.models.qwen_flash_next import Qwen38FlashNextCheckpointAdapter
from preprocess.fused_RTN.quant_loop import run_fused
from preprocess.fused_RTN import quant_loop
from preprocess.fused_RTN.rtn import rtn_channelwise
from preprocess.fused_RTN.stores import DeviceWeightStore
from preprocess.transforms.base import PreprocessContext
from preprocess.transforms.flex_awq_ssz import FlexAwqSszTransform, fake_quant_weight_ssz


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_RECIPE = ROOT / "preprocess/recipes/qwen4_35b_a3b.yaml"
EXTRA = {
    "model.language_model.layers.1.ple.key_proj.weight",
    "model.language_model.layers.1.ple.value_proj.weight",
    "mtp.fc_embedding.weight",
    "mtp.fc_hidden.weight",
    "mtp.layers.0.self_attn.o_proj.weight",
}
# Restore Flash-Next-style BF16 for the five Qwen4-MoE extras (opt-out via --ignore).
IGNORE_PLE_MTP = ",".join([
    r"re:.*\.ple\.(?:key_proj|value_proj)(?:\.|$)",
    r"re:^mtp\.fc_.*",
    r"re:^mtp\.layers\.\d+\.self_attn\.o_proj(?:\.|$)",
])


def _load_default_recipe() -> dict:
    return yaml.safe_load(DEFAULT_RECIPE.read_text(encoding="utf-8"))


def _pure_rtn_recipe() -> dict:
    """Default coverage without Flex/Smooth (adapter still quantizes PLE/MTP)."""
    recipe = _load_default_recipe()
    recipe["transforms"] = []
    fused = dict(recipe.get("fused") or {})
    fused["flex_on_globals"] = False
    recipe["fused"] = fused
    return recipe


def _flex_only_recipe() -> dict:
    """Default Flex AWQ path without Smooth (for streamed-ngram Flex tests)."""
    recipe = _load_default_recipe()
    recipe["transforms"] = ["flex_awq_ssz"]
    recipe.pop("flex_smooth_quant", None)
    return recipe


class Qwen4W8A8Tests(unittest.TestCase):
    def test_legacy_adapter_import_and_family_selection_are_preserved(self):
        from preprocess.fused_RTN.model_adapters import Qwen38FlashNextCheckpointAdapter as legacy
        from preprocess.fused_RTN.models import get_fused_policy, resolve_checkpoint_adapter

        self.assertIs(legacy, Qwen38FlashNextCheckpointAdapter)
        for model_type in ["qwen4_exp", "qwen4_exp_text", "qwen4_moe", "qwen4_moe_text"]:
            adapter = resolve_checkpoint_adapter(SimpleNamespace(model_type=model_type))
            self.assertIsInstance(adapter, Qwen38FlashNextCheckpointAdapter)
            self.assertIs(get_fused_policy(adapter), adapter)

    def setUp(self):
        torch.manual_seed(42)
        self.cpu = patch("torch.cuda.is_available", return_value=False)
        self.cpu.start()
        self.addCleanup(self.cpu.stop)

    def test_qwen4_moe_includes_ple_mtp_by_default_flash_next_does_not(self):
        moe = Qwen38FlashNextCheckpointAdapter(SimpleNamespace(
            model_type="qwen4_moe", text_config=SimpleNamespace(num_hidden_layers=2)
        ))
        nested = Qwen38FlashNextCheckpointAdapter(SimpleNamespace(
            model_type="qwen2_vl",
            text_config=SimpleNamespace(model_type="qwen4_moe_text", num_hidden_layers=2),
        ))
        exp = Qwen38FlashNextCheckpointAdapter(SimpleNamespace(
            model_type="qwen4_exp", text_config=SimpleNamespace(num_hidden_layers=2)
        ))
        self.assertTrue(moe.include_ple_mtp)
        self.assertTrue(nested.include_ple_mtp)
        self.assertFalse(exp.include_ple_mtp)
        self.assertEqual(
            moe.additional_quantizable_leaves,
            {"key_proj", "value_proj", "fc_embedding", "fc_hidden"},
        )
        self.assertEqual(exp.additional_quantizable_leaves, set())
        self.assertNotIn(r"re:^mtp\.fc_.*", moe.default_ignore_rules())
        self.assertIn(r"re:^mtp\.fc_.*", exp.default_ignore_rules())

    def test_deprecated_quantize_ple_mtp_recipe_option_is_ignored(self):
        adapter = Qwen38FlashNextCheckpointAdapter(SimpleNamespace(
            model_type="qwen4_moe", text_config=SimpleNamespace(num_hidden_layers=2)
        ))
        adapter.configure_fused_recipe(
            {"fused": {"quantize_ple_mtp": True, "flex_on_globals": False}},
            bits=4, activation_bits=8, pack_format="slimquant", weight_dtype="int8",
        )
        self.assertTrue(adapter.include_ple_mtp)

    def test_slimquant_metadata_omits_ple_mtp_until_plan_includes_them(self):
        from types import SimpleNamespace as NS
        from preprocess.fused_RTN.models.qwen_flash_next import QWEN4_PLE_MTP_MODULES

        adapter = Qwen38FlashNextCheckpointAdapter(SimpleNamespace(
            model_type="qwen4_moe", text_config=SimpleNamespace(num_hidden_layers=2)
        ))
        base_plan = NS(
            bits={
                "model.language_model.layers.0.self_attn.q_proj": 8,
                "model.language_model.layers.0.mlp.experts.gate_up_proj": 4,
            },
            ignore=list(adapter.default_ignore_rules()),
            bare_modules={"model.language_model.layers.0.mlp.experts.gate_up_proj"},
            weight_dtype="int8",
        )
        cfg = adapter.build_compression_config(
            base_plan, activation_bits=8, pack_format="slimquant",
        )
        w8 = cfg["mixed_precision"]["w8a8_include"]["modules"]
        for glob in QWEN4_PLE_MTP_MODULES:
            self.assertNotIn(glob, w8)

        with_ple = NS(
            bits={
                **base_plan.bits,
                "model.language_model.layers.1.ple.key_proj": 8,
                "model.language_model.layers.1.ple.value_proj": 8,
                "mtp.fc_embedding": 8,
                "mtp.fc_hidden": 8,
                "mtp.layers.0.self_attn.o_proj": 8,
            },
            ignore=list(adapter.default_ignore_rules()),
            bare_modules=set(base_plan.bare_modules),
            weight_dtype="int8",
        )
        cfg2 = adapter.build_compression_config(
            with_ple, activation_bits=8, pack_format="slimquant",
        )
        w8b = cfg2["mixed_precision"]["w8a8_include"]["modules"]
        for glob in QWEN4_PLE_MTP_MODULES:
            self.assertIn(glob, w8b)

    def test_pack_preserves_bf16_and_int_buffers_and_adds_exactly_five_targets(self):
        tensors = {}
        for i in range(2):
            p = f"model.language_model.layers.{i}"
            self.add_mlp(tensors, p)
            for leaf in ["in_proj_qkv", "in_proj_z", "out_proj", "in_proj_a", "in_proj_b"]:
                tensors[f"{p}.linear_attn.{leaf}.weight"] = torch.randn(8, 8).bfloat16()
        self.add_mlp(tensors, "mtp.layers.0")
        for p in ["model.language_model.layers.1", "mtp.layers.0"]:
            for leaf in ["q_proj", "k_proj", "v_proj", "o_proj"]:
                tensors[f"{p}.self_attn.{leaf}.weight"] = torch.randn(8, 8).bfloat16()
        for name in EXTRA:
            tensors.setdefault(name, torch.randn(8, 8).bfloat16())
        ple = "model.language_model.layers.1.ple"
        tensors[f"{ple}.ple_embedding.ngram_embedding.shard_0.weight"] = torch.randn(8, 8).bfloat16()
        tensors[f"{ple}.ple_embedding.ngram_heads_offsets"] = torch.tensor([0, 256, 65537])
        tensors[f"{ple}.norm_key.weight"] = torch.randn(8).bfloat16()
        tensors["lm_head.weight"] = torch.randn(8, 8).bfloat16()
        tensors["model.language_model.embed_tokens.weight"] = torch.randn(8, 8).bfloat16()
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            source = tmp / "source"
            source.mkdir()
            save_file(tensors, source / "model.safetensors")
            (source / "config.json").write_text(json.dumps({
                "model_type": "qwen4_moe",
                "text_config": {"num_hidden_layers": 2, "num_experts": 2},
            }))
            recipe_path = tmp / "pure_rtn.yaml"
            recipe_path.write_text(yaml.safe_dump(_pure_rtn_recipe()), encoding="utf-8")
            outputs = []
            for label, extra_args in [
                ("without_ple_mtp", ["--ignore", IGNORE_PLE_MTP]),
                ("with_ple_mtp", []),
            ]:
                out = tmp / label
                args = build_parser().parse_args([
                    "--model", str(source), "--save-dir", str(out),
                    "--preprocess-recipe", str(recipe_path), "--bits", "8",
                    "--pack-format", "compressed-tensors", "--device", "cpu",
                    "--max-shard-size-mb", "1",
                    *extra_args,
                ])
                run_fused(args)
                idx = json.loads((out / "model.safetensors.index.json").read_text())["weight_map"]
                result = {}
                for fname in set(idx.values()):
                    result.update(load_file(str(out / fname)))
                outputs.append(result)
                cfg = json.loads((out / "config.json").read_text())
                self.assertEqual(cfg["compression_config"], cfg["text_config"]["compression_config"])
                manifest = json.loads((out / "fused_rtn_manifest.json").read_text())
                self.assertEqual(manifest["config_section"], "compression_config")
                self.assertTrue(manifest["include_ple_mtp"])
                for key, value in tensors.items():
                    module = key[:-7] if key.endswith(".weight") else key
                    if module + ".weight_scale" in result:
                        self.assertEqual(result[key].dtype, torch.int8)
                        self.assertEqual(result[module + ".weight_scale"].dtype, torch.float32)
                        codes, scale = rtn_channelwise(value, 8, round_scale_bf16=False)
                        torch.testing.assert_close(result[key], codes, rtol=0, atol=0)
                        torch.testing.assert_close(result[module + ".weight_scale"], scale, rtol=0, atol=0)
                    else:
                        torch.testing.assert_close(result[key], value, rtol=0, atol=0)
            expected_scales = {k[:-7] + ".weight_scale" for k in EXTRA}
            self.assertEqual(set(outputs[1]) - set(outputs[0]), expected_scales)
            for k in EXTRA:
                self.assertEqual(outputs[0][k].dtype, torch.bfloat16)
                self.assertEqual(outputs[1][k].dtype, torch.int8)
            for k in set(outputs[0]) - EXTRA:
                torch.testing.assert_close(outputs[0][k], outputs[1][k], rtol=0, atol=0)

    @staticmethod
    def add_mlp(tensors, prefix):
        tensors[f"{prefix}.mlp.experts.gate_up_proj"] = torch.randn(2, 8, 8).bfloat16()
        tensors[f"{prefix}.mlp.experts.down_proj"] = torch.randn(2, 8, 4).bfloat16()
        for leaf in ["gate_proj", "up_proj", "down_proj"]:
            tensors[f"{prefix}.mlp.shared_expert.{leaf}.weight"] = torch.randn(8, 8).bfloat16()
        tensors[f"{prefix}.mlp.gate.weight"] = torch.randn(2, 8).bfloat16()

    def test_flex_int8_search_matches_rtn_grid(self):
        w = torch.randn(8, 16)
        q, scale = rtn_channelwise(w, 8, round_scale_bf16=False)
        torch.testing.assert_close(fake_quant_weight_ssz(w, step=1, bits=8), q.float() * scale,
                                   rtol=0, atol=0)
        self.assertLess((fake_quant_weight_ssz(w, step=1, bits=8) - w).square().mean(),
                        (fake_quant_weight_ssz(w, step=1) - w).square().mean())

    def test_flex_rtn_halfway_values_and_small_rows(self):
        w = torch.tensor([[9, 4.5], [11, -5.5], [0, 0], [1e-10, -3e-11]], dtype=torch.bfloat16)
        for bits in (4, 8):
            with self.subTest(bits=bits):
                codes, scale = rtn_channelwise(w, bits, round_scale_bf16=False)
                torch.testing.assert_close(
                    fake_quant_weight_ssz(w, step=1, bits=bits), codes.float() * scale,
                    rtol=0, atol=0,
                )

    def test_flex_fused_absorb_preserves_float_mlp(self):
        prefix = "model.language_model.layers.0.mlp.experts"
        wu, wd = torch.randn(2, 8, 8), torch.randn(2, 8, 4)
        store = DeviceWeightStore({prefix + ".gate_up_proj": wu.clone(),
                                   prefix + ".down_proj": wd.clone()}, torch.device("cpu"))
        ctx = PreprocessContext(
            model_dir="", config={}, device=torch.device("cpu"),
            adapter=Qwen38FlashNextAdapter(),
            recipe={"flex_awq_ssz": {"include": [prefix + ".gate_up_proj"],
                                    "weight_bits": 8, "ssz_step": 1, "search_step": 0.5}},
        )
        FlexAwqSszTransform().apply(store, ctx)
        x = torch.randn(5, 8)
        def forward(up, down):
            gate, val = (x @ up.T).chunk(2, dim=-1)
            return (torch.nn.functional.silu(gate) * val) @ down.T
        for e in range(2):
            torch.testing.assert_close(
                forward(wu[e], wd[e]),
                forward(store.get(prefix + ".gate_up_proj")[e], store.get(prefix + ".down_proj")[e]),
                rtol=1e-5, atol=1e-5,
            )

    def test_ngram_split_refuses_transform_targets_and_unknown_transforms(self):
        adapter = Qwen38FlashNextCheckpointAdapter(SimpleNamespace(
            model_type="qwen4_moe", text_config=SimpleNamespace(num_hidden_layers=2)
        ))
        table = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight"
        up = "model.language_model.layers.1.mlp.experts.gate_up_proj"
        keys = [table, up]
        self.assertEqual(adapter.split_preprocess_keys(
            keys, {"flex_awq_ssz": {"include": [up]}}, ["flex_awq_ssz"],
            preprocess_adapter_name="qwen3_8_flash_next"), ([up], [table]))
        for names, recipe in [
            (["flex_awq_ssz"], {"flex_awq_ssz": {"include": ["*ngram_embedding*"]}}),
            (["flex_unknown"], {}),
        ]:
            self.assertEqual(adapter.split_preprocess_keys(
                keys, recipe, names, preprocess_adapter_name="qwen3_8_flash_next"), (keys, []))

    def test_single_pass_flex_with_act_cache_and_streamed_ngram(self):
        tensors = {}
        main = "model.language_model.layers.0"
        mtp = "mtp.layers.0"
        for prefix in [main, mtp]:
            self.add_mlp(tensors, prefix)
        for key in EXTRA:
            # The tiny model's PLE is in block 0.
            key = key.replace("layers.1.ple", "layers.0.ple")
            tensors[key] = torch.randn(8, 8).bfloat16()
        table = f"{main}.ple.ple_embedding.ngram_embedding.shard_0.weight"
        tensors[table] = torch.randn(2048, 8).bfloat16()
        acts = {}
        for prefix in [main, mtp]:
            acts[prefix + ".mlp.experts.down_proj"] = torch.randn(2, 12, 4)
            acts[prefix + ".mlp.shared_expert.down_proj"] = torch.randn(12, 8)
        recipe = _flex_only_recipe()
        recipe["flex_awq_ssz"]["use_calib_acts"] = True
        # Independent float transform -> RTN reference, compared with the fused output.
        expected = DeviceWeightStore({k: v.clone() for k, v in tensors.items()}, torch.device("cpu"))
        FlexAwqSszTransform().apply(expected, PreprocessContext(
            model_dir="", config={}, recipe=recipe, device=torch.device("cpu"),
            adapter=Qwen38FlashNextAdapter(), act_stats=acts,
        ))
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            source, out = tmp / "source", tmp / "out"
            source.mkdir()
            save_file(tensors, source / "model.safetensors")
            (source / "config.json").write_text(json.dumps({
                "model_type": "qwen4_moe", "text_config": {"num_hidden_layers": 1, "num_experts": 2}
            }))
            recipe_path, acts_path = tmp / "recipe.yaml", tmp / "acts.pt"
            recipe_path.write_text(yaml.safe_dump(recipe), encoding="utf-8")
            torch.save(acts, acts_path)
            args = build_parser().parse_args([
                "--model", str(source), "--save-dir", str(out),
                "--preprocess-recipe", str(recipe_path), "--act-stats", str(acts_path),
                "--bits", "8", "--pack-format", "compressed-tensors", "--device", "cpu",
                "--layer-budget-gb", str(8192 / 1024**3),
            ])
            with patch.object(quant_loop, "_run_layer_group", wraps=quant_loop._run_layer_group) as run_group:
                run_fused(args)
            calls = [c.kwargs for c in run_group.call_args_list]
            self.assertEqual(len(calls), 2)
            for call in calls:
                self.assertEqual(bool(call["flex_names"]), table not in call["group"])
            self.assertEqual(args._act_stats.keys(), acts.keys())
            idx = json.loads((out / "model.safetensors.index.json").read_text())["weight_map"]
            result = {}
            for fname in set(idx.values()):
                result.update(load_file(str(out / fname)))
            for key in tensors:
                mod = key[:-7] if key.endswith(".weight") else key
                scale_key = mod + ".weight_scale"
                if scale_key in result:
                    q, scale = rtn_channelwise(expected.get(key), 8, round_scale_bf16=False)
                    torch.testing.assert_close(result[key], q, rtol=0, atol=0)
                    torch.testing.assert_close(result[scale_key], scale, rtol=0, atol=0)
                else:
                    torch.testing.assert_close(result[key], expected.get(key), rtol=0, atol=0)
            self.assertEqual(json.loads((out / "fused_rtn_manifest.json").read_text())["transforms"], ["flex_awq_ssz"])


if __name__ == "__main__":
    unittest.main()
