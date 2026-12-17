"""Model-independent contract and pipeline checks (CPU only)."""

import json
from pathlib import Path
import re
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from safetensors.torch import load_file, save_file

from preprocess.fused_RTN import quant_loop, recipe, targets
from preprocess.fused_RTN.cli import build_parser
from preprocess.fused_RTN.models import FusedModelPolicy, get_fused_policy
from preprocess.fused_RTN.models import registry


class OutputDirectoryTests(unittest.TestCase):
    def test_protect_source_and_ancestors_even_with_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "models" / "source"
            source.mkdir(parents=True)
            marker = source / "checkpoint"
            marker.touch()
            alias = root / "alias"
            alias.symlink_to(source, target_is_directory=True)
            for output in (source, source.parent, source / "pack", alias, alias / "pack"):
                with self.subTest(output=output), self.assertRaisesRegex(ValueError, "overlap"):
                    recipe.prepare_save_dir(str(output), model_dir=str(source), overwrite=True)
                self.assertTrue(marker.exists())

    def test_nonempty_output_requires_explicit_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, output = Path(tmp) / "source", Path(tmp) / "pack"
            source.mkdir()
            output.mkdir()
            marker = output / "old"
            marker.touch()
            with self.assertRaisesRegex(ValueError, "non-empty"):
                recipe.prepare_save_dir(str(output), model_dir=str(source), overwrite=False)
            self.assertTrue(marker.exists())
            recipe.prepare_save_dir(str(output), model_dir=str(source), overwrite=True)
            self.assertTrue(output.is_dir())
            self.assertFalse(marker.exists())


class DenseCheckpointAdapter:
    """A loading-only adapter with no inheritance from any local model family."""

    name = "test_dense"

    def prepare_config(self, config, world_size):
        pass

    def get_layer_prefix(self, index):
        return f"decoder.layers.{index}."

    def checkpoint_keys_for_model_key(self, key, weight_map):
        return [key]

    def resolve_ignore(self, ignore=None, quantize_only_experts=False, force_int8=None):
        return list(ignore or [])

    @staticmethod
    def match_ignore(name, rules):
        return any(re.match(r[3:], name) if r.startswith("re:") else r == name for r in rules)

    def is_routed_expert(self, name):
        return False

    def materialize_state_dict(self, tensors, keys, dtype, expected_shapes=None):
        return {k: tensors[k].to(dtype) for k in keys if k in tensors}


class ModelPolicyTests(unittest.TestCase):
    def test_default_policy_keeps_dependencies_and_has_no_model_targets(self):
        policy = get_fused_policy(DenseCheckpointAdapter())
        policy.configure_fused_recipe(
            {"fused": {"flex_on_globals": True}}, bits=8, activation_bits=8,
            pack_format="compressed-tensors", weight_dtype="int8",
        )
        keys = ["decoder.embedding.shard_0.weight", "decoder.layers.0.up_proj.weight"]
        self.assertEqual(policy.split_preprocess_keys(
            keys, {}, ["flex_awq_ssz"], preprocess_adapter_name="test_dense"), (keys, []))
        self.assertEqual(policy.manifest_metadata(), {})
        self.assertFalse(policy.additional_quantizable_leaves)
        refs = targets.module_refs_from_keys(keys, leaf_patterns=policy.additional_quantizable_leaf_patterns)
        self.assertEqual([r.module for r in refs], ["decoder.layers.0.up_proj"])
        with self.assertRaisesRegex(ValueError, "does not support fused options"):
            policy.configure_fused_recipe(
                {"fused": {"special_projection": True}}, bits=8, activation_bits=8,
                pack_format="compressed-tensors", weight_dtype="int8",
            )

    def test_registry_delegates_without_selecting_an_unrelated_local_model(self):
        module = ModuleType("src.models.registry")
        config = SimpleNamespace(model_type="test_dense")
        adapter = DenseCheckpointAdapter()
        with patch.dict(sys.modules, {"src.models.registry": module}):
            with patch.object(module, "get_model_adapter", return_value=adapter, create=True) as resolve:
                self.assertIs(registry.resolve_checkpoint_adapter(config), adapter)
                resolve.assert_called_once_with(config)

    def test_model_hook_can_define_its_own_scope_metadata_and_partition(self):
        class CustomPolicy(FusedModelPolicy):
            additional_quantizable_leaves = {"special_projection"}
            supported_recipe_options = FusedModelPolicy.supported_recipe_options | {"special_projection"}

            def manifest_metadata(self):
                return {"custom_projection": True}

            def split_preprocess_keys(self, keys, recipe, transform_names, *, preprocess_adapter_name):
                return [keys[0]], list(keys[1:])

        policy = CustomPolicy()
        self.assertIs(get_fused_policy(policy), policy)
        policy.configure_fused_recipe(
            {"fused": {"special_projection": True}}, bits=8, activation_bits=8,
            pack_format="compressed-tensors", weight_dtype="int8",
        )
        refs = targets.module_refs_from_keys(
            ["decoder.layers.0.special_projection.weight"],
            leaves=targets.QUANTIZABLE_LEAVES | policy.additional_quantizable_leaves,
        )
        self.assertEqual(len(refs), 1)
        self.assertEqual(policy.manifest_metadata(), {"custom_projection": True})
        self.assertEqual(policy.split_preprocess_keys(
            ["dependent", "independent"], {}, [], preprocess_adapter_name="test"),
            (["dependent"], ["independent"]))

    def test_generic_w8a8_pipeline_with_loading_only_adapter(self):
        torch.manual_seed(3)
        tensors = {
            "decoder.layers.0.up_proj.weight": torch.randn(8, 8).bfloat16(),
            "decoder.layers.0.down_proj.weight": torch.randn(8, 8).bfloat16(),
            "decoder.layers.0.norm.weight": torch.randn(8).bfloat16(),
        }
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            source, output = tmp / "source", tmp / "output"
            source.mkdir()
            (source / "config.json").write_text(json.dumps({
                "model_type": "test_dense", "num_hidden_layers": 1,
            }))
            save_file(tensors, source / "model.safetensors")
            recipe = tmp / "recipe.yaml"
            recipe.write_text("adapter: test_dense\ntransforms: []\n")
            args = build_parser().parse_args([
                "--model", str(source), "--save-dir", str(output),
                "--preprocess-recipe", str(recipe), "--device", "cpu",
                "--bits", "8", "--pack-format", "compressed-tensors",
            ])
            with patch.object(quant_loop, "resolve_checkpoint_adapter", return_value=DenseCheckpointAdapter()), \
                 patch("preprocess.adapters.get_adapter", return_value=SimpleNamespace(name="test_dense")), \
                 patch("torch.cuda.is_available", return_value=False):
                quant_loop.run_fused(args)
            config = json.loads((output / "config.json").read_text())
            manifest = json.loads((output / "fused_rtn_manifest.json").read_text())
            self.assertEqual(config["quantization_config"]["quant_method"], "compressed-tensors")
            self.assertEqual(manifest["quantized_modules"], 2)
            self.assertNotIn("include_ple_mtp", manifest)
            index = json.loads((output / "model.safetensors.index.json").read_text())["weight_map"]
            packed = {}
            for fname in set(index.values()):
                packed.update(load_file(str(output / fname)))
            self.assertEqual(packed["decoder.layers.0.up_proj.weight"].dtype, torch.int8)
            torch.testing.assert_close(packed["decoder.layers.0.norm.weight"],
                                       tensors["decoder.layers.0.norm.weight"], rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
