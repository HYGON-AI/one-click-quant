"""CPU regression test for a single SlimQuant index with W4 main and W8 MTP experts."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import torch
from safetensors.torch import load_file, save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from pack_qwen4_slimquant import build_plan, pack_checkpoint, validate_slimquant_plan
from preprocess.fused_RTN.models.qwen_flash_next import Qwen38FlashNextCheckpointAdapter


ROOT = Path(__file__).resolve().parents[3]
LAUNCHER = ROOT / "examples/qwen/Qwen4-35B-A3B/run-qwen4-35b-a3b-moe-quant-w4a8-slimquant.sh"


class Qwen4LauncherTests(unittest.TestCase):
    """Capture commands without starting GPU jobs."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)
        for name in ("torchrun", "python"):
            stub = self.work / name
            stub.write_text(f'#!/bin/sh\nprintf "%s\\n" "$@" > {name}.args\n')
            stub.chmod(0o755)

    def launch(self, script, *args):
        env = dict(os.environ, PATH=str(self.work) + os.pathsep + os.environ["PATH"])
        result = subprocess.run(
            ["bash", str(script), "--model", "original model", *args],
            cwd=self.work, env=env, capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_full_gptq_and_packing_arguments(self):
        self.launch(
            LAUNCHER, "--packed-dir", "packed", "--save-dir", "my gptq", "--ple-mtp-w8a8",
            "--nproc", "2", "--master-port", "12345", "--dataset", "my data",
            "--max-shard-size-mb", "512", "--log-dir", "logs",
        )
        quant = (self.work / "torchrun.args").read_text().splitlines()
        pack = (self.work / "python.args").read_text().splitlines()
        self.assertIn(str(ROOT / "utils/MoE-Quant/quant.py"), quant)
        self.assertIn("--nproc-per-node=2", quant)
        self.assertEqual(quant[quant.index("--master_port") + 1], "12345")
        self.assertEqual(quant[quant.index("--dataset_name_or_path") + 1], "my data")
        self.assertNotIn("--ple-mtp-w8a8", quant)
        self.assertEqual(pack[0], str(ROOT / "utils/MoE-Quant/pack_qwen4_slimquant.py"))
        self.assertEqual(pack[pack.index("--quantized_model_path") + 1], "my gptq")
        self.assertEqual(pack[pack.index("--max-shard-size-mb") + 1], "512")
        self.assertIn("--ple-mtp-w8a8", pack)
        self.assertTrue(list((self.work / "logs").glob("*.log")))

    def test_check_modes_skip_torchrun(self):
        for mode, args in (("--dry-run", ["--save-dir", "gptq"]), ("--verify-gptq", ["--pack-only", "gptq"])):
            self.launch(LAUNCHER, "--packed-dir", "packed", *args, mode)
            self.assertFalse((self.work / "torchrun.args").exists())
            pack = (self.work / "python.args").read_text().splitlines()
            self.assertIn(mode, pack)
            self.assertEqual(pack[pack.index("--quantized_model_path") + 1], "gptq")

    def test_log_directory_does_not_pollute_output(self):
        result = subprocess.run(
            ["bash", str(LAUNCHER), "--model", "model", "--save-dir", "tmp",
             "--packed-dir", "out", "--log-dir", "out/logs", "--dry-run"],
            cwd=self.work, capture_output=True, text=True,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("--log-dir", result.stderr)
        self.assertFalse((self.work / "out").exists())

    def test_fused_launchers_require_explicit_overwrite(self):
        scripts = list(LAUNCHER.parent.glob("run-*-fused-rtn-*.sh"))
        self.assertTrue(scripts)
        for script in scripts:
            for flags in ([], ["--overwrite-save-dir"]):
                with self.subTest(script=script.name, flags=flags):
                    self.launch(script, "--save-dir", "pack", *flags)
                    args = (self.work / "torchrun.args").read_text().splitlines()
                    self.assertEqual(args.count("--overwrite-save-dir"), len(flags))


class Qwen4SlimQuantTest(unittest.TestCase):
    def setUp(self):
        tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(tmpdir.cleanup)
        tmp = tmpdir.name
        source, gptq, output = [Path(tmp) / p for p in ("source", "gptq", "out")]
        source.mkdir()
        gptq.mkdir()
        main, mtp = "model.language_model.layers.0", "mtp.layers.0"
        config = {
            "model_type": "qwen4_moe",
            "text_config": {"num_hidden_layers": 1, "num_experts": 1, "split_ngram_parts": 1},
        }
        (source / "config.json").write_text(json.dumps(config))
        modules = [
            "model.language_model.embed_tokens", "lm_head", "mtp.fc_embedding", "mtp.fc_hidden",
            main + ".ple.key_proj", main + ".ple.value_proj",
            main + ".ple.ple_embedding.ngram_embedding.shard_0",
        ]
        for layer in (main, mtp):
            modules.extend(f"{layer}.self_attn.{p}_proj" for p in ("q", "k", "v", "o"))
        weights = {m + ".weight": torch.ones(4, 4, dtype=torch.bfloat16) for m in modules}
        for layer in (main, mtp):
            for proj, rows in (("gate_up_proj", 8), ("down_proj", 4)):
                weights[f"{layer}.mlp.experts.{proj}"] = torch.ones(1, rows, 4, dtype=torch.bfloat16)
        save_file(weights, source / "test.safetensors")
        (source / "model.safetensors.index.json").write_text(json.dumps({
            "weight_map": dict.fromkeys(weights, "test.safetensors")
        }))
        torch.save({
            "complete": True, "bits": 4, "sym": True, "group_size": None,
            "ignore": [r"re:^mtp\..*", r"re:.*ple\..*", r"re:.*ngram_embedding.*"],
            "force_int8": [r"re:.*self_attn\.(q|k|v)_proj$"],
        }, gptq / "metadata.pt")
        for proj in ("gate", "up", "down", "q", "k", "v"):
            bits = 8 if proj in ("q", "k", "v") else 4
            prefix = "self_attn" if bits == 8 else "mlp.experts.0"
            folder = gptq / f"{main}.{prefix}.{proj}_proj"
            folder.mkdir()
            zero = 2 ** (bits - 1)
            torch.save({
                "bits": bits, "qweight": torch.full((4, 4), zero + 1, dtype=torch.uint8),
                "scale": torch.ones(4, 1), "zero": torch.full((4, 1), zero),
            }, folder / "quantized_weight.pt")

        self.source, self.gptq, self.output = source, gptq, output
        self.main, self.mtp, self.weights = main, mtp, weights

    def test_extra_rtn_preserves_main_exclusion_in_shared_regex(self):
        config = json.loads((self.source / "config.json").read_text())
        weight_map = dict.fromkeys(self.weights, "test.safetensors")
        skipped = self.main + ".mlp.shared_expert.down_proj"
        weight_map[skipped + ".weight"] = "test.safetensors"
        meta_file = self.gptq / "metadata.pt"
        meta = torch.load(meta_file, weights_only=True)
        meta["ignore"].append(r"re:.*layers\.0\.(?:mlp\.shared_expert\.down_proj|ple\.key_proj)$")
        torch.save(meta, meta_file)
        adapter, plan, config = build_plan(config, weight_map, self.gptq, ple_mtp_w8a8=True)
        self.assertNotIn(skipped, plan.bits)
        self.assertTrue(adapter.match_ignore(skipped, config["ignore"]))
        self.assertEqual(plan.bits[self.main + ".ple.key_proj"], 8)
        config["ignore"] = []
        with self.assertRaisesRegex(ValueError, "disagrees with the plan"):
            validate_slimquant_plan(adapter, weight_map, plan, config)

    def test_pack_only_launcher_from_outside_repository(self):
        cmd = ["bash", str(LAUNCHER), "--model", str(self.source), "--packed-dir", str(self.output)]
        env = dict(os.environ, PYTHONPATH="")
        run = subprocess.run(
            cmd + ["--save-dir", str(self.gptq), "--pack-only", "--ple-mtp-w8a8"],
            cwd=self.source.parent, env=env, capture_output=True, text=True,
        )
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        config = json.loads((self.output / "config.json").read_text())
        self.assertEqual(config["text_config"]["ple_embedding_dtype"], "int8")
        run = subprocess.run(
            cmd + ["--pack-only", str(self.gptq)], cwd=self.source.parent, env=env,
            capture_output=True, text=True,
        )
        self.assertNotEqual(run.returncode, 0)
        self.assertIn("empty directory", run.stderr)

    def test_fast_and_full_checks_do_not_write_weights(self):
        args = self.source, self.gptq, self.output, 1
        pack_checkpoint(*args, verify_gptq=True)
        pack_checkpoint(*args, verify_gptq=True, ple_mtp_w8a8=True)
        expert = self.gptq / (self.main + ".mlp.experts.0.up_proj") / "quantized_weight.pt"
        expert.write_bytes(b"")
        pack_checkpoint(*args, dry_run=True)
        with self.assertRaisesRegex(ValueError, "up_proj/quantized_weight.pt"):
            pack_checkpoint(*args, verify_gptq=True)
        self.assertFalse(self.output.exists())

    def test_verify_dense_projection_metadata(self):
        path = self.gptq / (self.main + ".self_attn.q_proj") / "quantized_weight.pt"
        original = torch.load(path, weights_only=True)
        for key, bad in [
            ("bits", 4), ("qweight", original["qweight"][:2]),
            ("scale", torch.zeros(4, 1)), ("zero", torch.ones(4, 1)),
        ]:
            with self.subTest(field=key):
                torch.save(dict(original, **{key: bad}), path)
                with self.assertRaisesRegex(ValueError, "q_proj/quantized_weight.pt"):
                    pack_checkpoint(self.source, self.gptq, self.output, 1, verify_gptq=True)
                self.assertFalse(self.output.exists())

    def test_default_checkpoint_preserves_ple_and_uses_int4_mtp(self):
        pack_checkpoint(self.source, self.gptq, self.output, 1)
        index = json.loads((self.output / "model.safetensors.index.json").read_text())["weight_map"]
        key = self.mtp + ".mlp.experts.down_proj"
        self.assertEqual(load_file(self.output / index[key])[key].shape[-1], 2)
        for key in self.weights:
            if ".ple." in key:
                self.assertNotIn(key.removesuffix(".weight") + ".weight_scale", index)
                torch.testing.assert_close(load_file(self.output / index[key])[key], self.weights[key])
        config = json.loads((self.output / "config.json").read_text())
        self.assertNotIn("ngram_embedding", config["compression_config"]["mixed_precision"])

    def test_shared_index_and_expert_widths(self):
        source, gptq, output = self.source, self.gptq, self.output
        main, mtp, weights = self.main, self.mtp, self.weights
        pack_checkpoint(source, gptq, output, 1, ple_mtp_w8a8=True)
        self.assertFalse((output / "main").exists() or (output / "mtp").exists())
        index = json.loads((output / "model.safetensors.index.json").read_text())["weight_map"]
        result = {}
        for filename in set(index.values()):
            shard = load_file(output / filename)
            self.assertTrue(result.keys().isdisjoint(shard))
            result.update(shard)
        self.assertEqual(result.keys(), index.keys())
        self.assertTrue(weights.keys() <= result.keys())
        for proj in ("gate_up_proj", "down_proj"):
            key = f"{main}.mlp.experts.{proj}"
            self.assertEqual(result[key].shape[-1], 2)
            self.assertTrue((result[key] == 0x11).all())
            self.assertTrue((result[key + ".weight_scale"] == 1 / 16).all())
            key = f"{mtp}.mlp.experts.{proj}"
            self.assertEqual(result[key].shape, weights[key].shape)
            self.assertTrue((result[key] == 127).all())
            self.assertTrue((result[key + ".weight_scale"] == 1 / 127).all())
        cfg = json.loads((output / "config.json").read_text())
        q = cfg["compression_config"]
        self.assertEqual(q, cfg["text_config"]["compression_config"])
        self.assertEqual(cfg["text_config"]["ple_embedding_dtype"], "int8")
        mixed = q["mixed_precision"]
        self.assertFalse(any(p.startswith("mtp.") for p in mixed["experts"]["modules"]))
        self.assertIn("mtp.layers.*.mlp.experts.down_proj", mixed["w8a8_include"]["modules"])
        for layer, ignored in [(main, True), (mtp, False)]:
            module = layer + ".self_attn.o_proj"
            self.assertEqual(Qwen38FlashNextCheckpointAdapter.match_ignore(module, q["ignore"]), ignored)
            self.assertEqual(result[module + ".weight"].dtype, torch.bfloat16 if ignored else torch.int8)


if __name__ == "__main__":
    unittest.main()
