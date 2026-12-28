# SPDX-License-Identifier: Apache-2.0
"""Tiny CPU-only fixtures for the Hy4.1 Flash converter. No model download."""

import hashlib
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import quantize_hy41_flash_mixed_int4_fp8 as q


def bf16(row):
    # All fixture values are exactly representable.
    return b"".join(struct.pack("<f", v)[2:] for v in row)


def fixture(root):
    """Keep the original layer names/counts with small matrices on three shards."""
    source = root / "bf"
    source.mkdir()
    q.save(
        source / "config.json",
        {
            "model_type": "hy_v4_flash",
            "text_config": {
                "num_hidden_layers": 42,
                "first_k_dense_replace": 1,
                "n_routed_experts": 2,
                "routed_expert_hidden_size": 8,
                "moe_intermediate_size": 8,
            },
            "dfly_num_hidden_layers": 5,
            "dfly_has_own_lm_head": False,
        },
    )
    (source / "LICENSE").write_text("test")
    for name in ("tokenizer.json", "tokenizer_config.json"):
        q.save(source / name, {})

    row = bf16([-7, -3, -2, -1, 0, 1, 2, 7])
    fp8 = bf16([448, -448, 1, -1, 0, 0.5, 2, 0.125]) + bytes(16)
    dense = ("BF16", [2, 8], fp8)
    main = {
        "lm_head.weight": dense,
        "model.layers.0.self_attn.q_b_proj.weight": dense,
        "model.layers.1.mlp.shared_experts.up_proj.weight": dense,
        "model.layers.1.mlp.gate.e_score_correction_bias": ("F32", [2], bytes(8)),
    }
    for i in range(1, 42):
        for proj in ("linear_gate", "q_b_proj", "o_proj"):
            main[f"model.layers.{i}.self_attn.{proj}.weight"] = dense
        for proj, rows in (("gate_up_proj", 16), ("down_proj", 8)):
            main[f"model.layers.{i}.mlp.experts.{proj}"] = (
                "BF16",
                [2, rows, 8],
                (row + bytes(16)) * rows,
            )
    draft = {}
    for i in range(5):
        for layer, names in (
            ("self_attn", ("q_b_proj", "o_proj", "linear_gate")),
            ("mlp", ("gate_proj", "up_proj", "down_proj")),
        ):
            for name in names:
                draft[f"model.dfly_layers.{i}.{layer}.{name}.weight"] = dense
    for name in ("gate_proj", "up_proj", "down_proj", "out_proj"):
        draft[f"model.dfly_layers.logit_correction.{name}.weight"] = ("BF16", [2, 8], row + bytes(16))
    index = {}
    for i, data in enumerate((main, draft, {"vit.embeddings.patch_embedding.weight": dense}), 1):
        layout = {k: {"dtype": v[0], "shape": v[1]} for k, v in data.items()}
        meta, header = q.encode_header(layout)
        shard = f"model-{i:05d}-of-00003.safetensors"
        (source / shard).write_bytes(meta + b"".join(data[k][2] for k in header))
        index.update({key: shard for key in header})
    q.save(source / q.INDEX, {"weight_map": index})
    return source


class TestChannel(unittest.TestCase):
    def test_reject_truncated_shard(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "truncated"
            meta, _ = q.encode_header({"weight": {"dtype": "U8", "shape": [2]}})
            path.write_bytes(meta + b"x")
            with self.assertRaisesRegex(ValueError, "file size"):
                q.read_header(path)

    def test_reject_short_header(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "short"
            path.write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "Truncated header"):
                q.read_header(path)

    def test_reject_existing_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            with self.assertRaisesRegex(ValueError, "already exists"):
                q.run(p / "bf", p)

    def test_int4_scale_search_and_packing(self):
        # The first channel needs the /8 candidate to represent -8 exactly.
        row = [-8, -7, -2, -1, 0, 1, 2, 7]
        raw = bytearray(bf16(row + [2 * v for v in row] + [0] * 8))
        packed, scales, (_, error, baseline) = q.quantize(raw, 3, 8, 4)
        self.assertEqual(scales, bf16([1, 2, 1]))
        self.assertEqual(packed, bytes.fromhex("10 76 98 fa" * 2 + "88 88 88 88"))
        self.assertEqual(error, 0)
        self.assertGreater(baseline, error)

    def test_int4_nearly_tied_scales(self):
        # Both scales (1 and 15/16) initially give SSE 1/4. In the second
        # lane, tiny residuals round away only for the latter scale.
        row = [-7.5, 4, 4, 4, 4, 0, 0, 0]
        tail = [0, 2**-14, 0, 0, 0, 0, 0, 0] * 8
        values = row + [0] * len(tail) + row + tail
        _, scales, _ = q.quantize(bytearray(bf16(values)), 2, len(row) + len(tail), 4)
        self.assertEqual(scales, bf16([1, 15 / 16]))

    def test_fp8_round_to_even(self):
        # The first two entries fix the scale at 1. Include subnormal ties.
        row = [448, -448, 1.0625, 1.1875, 2**-10, 3 * 2**-10, -1.0625, 0]
        raw = bytearray(bf16(row + [0] * 8))
        codes, scales, _ = q.quantize(raw, 2, 8, 8)
        self.assertEqual(scales, struct.pack("<ff", 1, 1))
        self.assertEqual(codes, bytes.fromhex("7e fe 38 3a 00 02 b8 00") + bytes(8))

    def test_reject_nonfinite(self):
        for bits in (4, 8):
            with self.assertRaisesRegex(ValueError, "Non-finite"):
                q.quantize(bytearray(bf16([float("nan")] * 8)), 1, 8, bits)

    def test_requires_bf16_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = fixture(Path(tmp))
            config = q.load(source / "config.json")
            for field, value in (
                ("dfly_has_own_lm_head", True),
                ("quantization_config", {"format": "mixed-precision"}),
                ("dfly_num_hidden_layers", 4),
            ):
                with self.subTest(field=field), self.assertRaisesRegex(ValueError, "unquantized"):
                    q.channel_config({**config, field: value})

    def test_missing_weight_or_invalid_shape(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = fixture(Path(tmp))
            _, shards, sources = q.read_checkpoint(src)
            cfg = q.load(src / "config.json")["text_config"]
            key = "model.layers.1.mlp.experts.down_proj"
            path, offset, tensor = sources[key]
            for missing in ("lm_head.weight", key, "model.dfly_layers.logit_correction.out_proj.weight"):
                with self.subTest(missing=missing), self.assertRaisesRegex(ValueError, "Missing BF16"):
                    q.plan_checkpoint(shards, {k: v for k, v in sources.items() if k != missing}, cfg)
            for change in (
                {"dtype": "F32"},
                {"shape": [2, 8]},
                {"shape": [2, 8, 7]},
                {"shape": [2, 16, 8]},
            ):
                bad = {key: (path, offset, {**tensor, **change})}
                with self.subTest(change=change), self.assertRaises(ValueError):
                    q.plan_checkpoint(shards, {**sources, **bad}, cfg)
            with self.assertRaisesRegex(ValueError, "Conflicting"):
                q.plan_checkpoint(shards, {**sources, key + "_scale": sources[key]}, cfg)

    def test_mixed_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = fixture(root)
            out = root / "converted"
            cmd = [
                sys.executable,
                str(Path(q.__file__).resolve()),
                "--input-dir",
                str(src),
                "--output-dir",
                str(out),
                "--workers",
                "2",
            ]
            subprocess.run(cmd + ["--check-only"], check=True)
            self.assertFalse(out.exists())
            subprocess.run(cmd, check=True)
            index, _, sources = q.read_checkpoint(out)
            original, _, inputs = q.read_checkpoint(src)

            def read(name, shape):
                path, offset, tensor = sources[name]
                self.assertEqual(tensor["shape"], shape)
                return path.read_bytes()[offset : offset + q.size(tensor)]

            # The base head stays BF16. Its separately quantized copy belongs to the draft shard.
            head = bytes.fromhex("7e fe 38 b8 00 30 40 20") + bytes(8)
            self.assertNotEqual(index["lm_head.weight"], index[q.DRAFT_HEAD])
            self.assertEqual(index[q.DRAFT_HEAD], index["model.dfly_layers.0.mlp.down_proj.weight"])
            self.assertEqual(read(q.DRAFT_HEAD, [2, 8]), head)
            self.assertEqual(read(q.DRAFT_HEAD + "_scale", [2, 1]), struct.pack("<ff", 1, 1))
            for name in (
                "lm_head.weight",
                "model.layers.0.self_attn.q_b_proj.weight",
                "model.layers.1.mlp.shared_experts.up_proj.weight",
                "model.layers.1.mlp.gate.e_score_correction_bias",
            ):
                path, offset, tensor = inputs[name]
                self.assertEqual(
                    read(name, tensor["shape"]), path.read_bytes()[offset : offset + q.size(tensor)]
                )
            vit = original["vit.embeddings.patch_embedding.weight"]
            self.assertEqual((src / vit).read_bytes(), (out / vit).read_bytes())

            for name in ("gate_proj", "up_proj", "down_proj", "out_proj"):
                stem = f"model.dfly_layers.logit_correction.{name}.weight"
                self.assertEqual(read(stem + "_shape", [2]), struct.pack("<qq", 2, 8))
                self.assertEqual(
                    read(stem + "_packed", [2, 1]), bytes.fromhex("51 76 98 fa 88 88 88 88")
                )
                self.assertNotIn(stem, index)
            key = "model.layers.1.mlp.experts.down_proj"
            self.assertEqual(
                read(key + "_packed", [2, 8, 1]), bytes.fromhex("51 76 98 fa 88 88 88 88") * 8
            )
            self.assertEqual(read(key + "_scale", [2, 8, 1]), bf16([1, 1] * 8))
            self.assertNotIn(key + "_shape", index)
            self.assertNotIn(key, index)

            config = q.load(out / "config.json")
            self.assertFalse(q.load(src / "config.json")["dfly_has_own_lm_head"])
            self.assertTrue(config["dfly_has_own_lm_head"])
            proof = config["dfly_lm_head_provenance"]
            self.assertEqual(proof["weight_sha256"], hashlib.sha256(head).hexdigest())
            self.assertEqual(
                proof["base_sha256"], hashlib.sha256(read("lm_head.weight", [2, 8])).hexdigest()
            )
            groups = config["quantization_config"]["config_groups"]
            draft = groups["draft_fp8_block_dfly"]
            for group, bits, strategy in (
                (groups["moe_int4"], 4, "token"),
                (groups["linear_fp8"], 8, "group"),
                (draft, 8, "tensor"),
                (draft["dfly_lc_proj"], 4, "token"),
                (draft["dfly_private_lm_head"], 8, "group"),
            ):
                self.assertEqual(group["weights"]["strategy"], "channel")
                self.assertEqual(group["weights"]["num_bits"], bits)
                self.assertEqual(group["input_activations"]["strategy"], strategy)
                self.assertNotIn("group_size", group["weights"])
                self.assertNotIn("block_structure", group["weights"])
            report = q.load(out / "per_channel_report.json")
            self.assertEqual(report["quantized_tensors"], 240)
            self.assertEqual(report["generated_shape_tensors"], 4)
            self.assertEqual(report["unchanged_tensors"], 5)
            self.assertEqual(report["tensors"], 489)
            for line in (out / "SHA256SUMS").read_text().splitlines():
                self.assertEqual(q.sha256(out / line[66:]), line[:64])


if __name__ == "__main__":
    unittest.main()
