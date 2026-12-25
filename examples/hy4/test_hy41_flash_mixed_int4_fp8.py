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


def checkpoint(root, config, data):
    root.mkdir()
    q.save(root / "config.json", config)
    (root / "LICENSE").write_text("test")
    for name in ("tokenizer.json", "tokenizer_config.json"):
        q.save(root / name, {})
    layout = {k: {"dtype": v[0], "shape": v[1]} for k, v in data.items()}
    meta, header = q.encode_header(layout)
    shard = "model-00001-of-00001.safetensors"
    payload = b"".join(data[k][2] for k in header)
    (root / shard).write_bytes(meta + payload)
    q.save(root / q.INDEX, {"weight_map": {k: shard for k in header}})


def fixture(root):
    # Keep the official group counts but use eight columns and only two rows.
    bf, tpl = {}, {}
    x = bf16([-7, -3, -2, -1, 0, 1, 2, 7]) + bytes(16)
    y = bf16([448, -448, 1, -1, 0, 0.5, 2, 0.125]) + bytes(16)
    for i in range(86):
        expert = i < 82
        key = (
            f"model.layers.{i}.mlp.experts.down_proj"
            if expert
            else f"model.dfly_layers.logit_correction.{i}.weight"
        )
        prefix = [2, 1] if expert else [2]
        bf[key] = ("BF16", prefix + [8], x)
        tpl[key + "_packed"] = ("I32", prefix + [1], bytes(8))
        tpl[key + "_scale"] = ("BF16", prefix + [2], bytes(8))
    for i in range(154):
        key = q.DRAFT_HEAD if i == 0 else f"model.layers.{i}.linear.weight"
        bf["lm_head.weight" if i == 0 else key] = ("BF16", [2, 8], y)
        tpl[key] = ("F8_E4M3", [2, 8], bytes(16))
        tpl[key + "_scale"] = ("F32", [1, 1], bytes(4))
    tpl["untouched"] = ("U8", [4], b"test")
    w4 = {"num_bits": 4, "type": "int", "strategy": "group", "group_size": 4}
    w8 = {"num_bits": 8, "type": "float", "strategy": "block", "block_structure": [2, 8]}
    draft = {"weights": w8, "head": {"weights": w8}, "correction": {"weights": w4}}
    groups = {
        "draft": draft,
        "experts": {"weights": w4, "input_activations": {"strategy": "token"}},
        "linear": {"weights": w8},
    }
    config = {
        "text_config": {},
        "quantization_config": {"config_groups": groups},
        "dfly_has_own_lm_head": True,
        "dfly_lm_head_provenance": {"base_sha256": hashlib.sha256(y).hexdigest()},
    }
    checkpoint(root / "bf", {"text_config": {}}, bf)
    checkpoint(root / "template", config, tpl)


class TestChannel(unittest.TestCase):
    def test_reject_truncated_shard(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "truncated"
            meta, _ = q.encode_header({"weight": {"dtype": "U8", "shape": [2]}})
            path.write_bytes(meta + b"x")
            with self.assertRaisesRegex(ValueError, "file size"):
                q.read_header(path)

    def test_reject_existing_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            with self.assertRaisesRegex(ValueError, "already exists"):
                q.run(p / "bf", p / "template", p)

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
        tail = [0, 2 ** -14, 0, 0, 0, 0, 0, 0] * 8
        values = row + [0] * len(tail) + row + tail
        _, scales, _ = q.quantize(bytearray(bf16(values)), 2, len(row) + len(tail), 4)
        self.assertEqual(scales, bf16([1, 15 / 16]))

    def test_fp8_round_to_even(self):
        # The first two entries fix the scale at 1. Include subnormal ties.
        row = [448, -448, 1.0625, 1.1875, 2 ** -10, 3 * 2 ** -10, -1.0625, 0]
        raw = bytearray(bf16(row + [0] * 8))
        codes, scales, _ = q.quantize(raw, 2, 8, 8)
        self.assertEqual(scales, struct.pack("<ff", 1, 1))
        self.assertEqual(codes, bytes.fromhex("7e fe 38 3a 00 02 b8 00") + bytes(8))

    def test_reject_nonfinite(self):
        for bits in (4, 8):
            with self.assertRaisesRegex(ValueError, "Non-finite"):
                q.quantize(bytearray(bf16([float("nan")] * 8)), 1, 8, bits)

    def test_mixed_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixture(root)
            out = root / "converted"
            cmd = [
                sys.executable,
                str(Path(q.__file__).resolve()),
                "--input-dir",
                str(root / "bf"),
                "--template-dir",
                str(root / "template"),
                "--output-dir",
                str(out),
                "--workers",
                "1",
            ]
            subprocess.run(cmd + ["--check-only"], check=True)
            self.assertFalse(out.exists())
            subprocess.run(cmd, check=True)
            index, _, sources = q.read_checkpoint(out)
            self.assertEqual(index, q.load(root / "template" / q.INDEX)["weight_map"])

            def read(name, shape):
                path, offset, tensor = sources[name]
                self.assertEqual(tensor["shape"], shape)
                return path.read_bytes()[offset : offset + q.size(tensor)]

            key = "model.layers.0.mlp.experts.down_proj"
            self.assertEqual(read(key + "_packed", [2, 1, 1]), bytes.fromhex("51 76 98 fa 88 88 88 88"))
            self.assertEqual(read(key + "_scale", [2, 1, 1]), bf16([1, 1]))
            head = bytes.fromhex("7e fe 38 b8 00 30 40 20") + bytes(8)
            self.assertEqual(read(q.DRAFT_HEAD, [2, 8]), head)
            self.assertEqual(read(q.DRAFT_HEAD + "_scale", [2, 1]), struct.pack("<ff", 1, 1))
            self.assertEqual(read("untouched", [4]), b"test")
            config = q.load(out / "config.json")
            self.assertEqual(
                config["dfly_lm_head_provenance"]["weight_sha256"], hashlib.sha256(head).hexdigest()
            )
            groups = config["quantization_config"]["config_groups"]
            self.assertEqual(groups["experts"]["input_activations"], {"strategy": "token"})
            self.assertNotIn("group_size", groups["experts"]["weights"])
            self.assertNotIn("block_structure", groups["linear"]["weights"])
            self.assertEqual(groups["draft"]["head"]["weights"]["strategy"], "channel")
            self.assertEqual(q.load(out / "per_channel_report.json")["quantized_tensors"], 240)
            for line in (out / "SHA256SUMS").read_text().splitlines():
                self.assertEqual(q.sha256(out / line[66:]), line[:64])


if __name__ == "__main__":
    unittest.main()
