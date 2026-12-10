# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Lightweight CPU unit tests for Kimi-K3.1-Pro quantization utilities."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch
import yaml
from safetensors.torch import save_file

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import kimi_k31_mxfp4_to_int4 as p1  # noqa: E402
import quantize_kimi_k31_mixed_w4a8_w8a8 as p2  # noqa: E402
import collect_acts_kimi_k31_stream as calib  # noqa: E402


def _unpack_int4_nibbles(packed: torch.Tensor) -> torch.Tensor:
    """Unpack slimquant_w4a8 nibble-paired int8/uint8 back to signed int8 (-8..7)."""
    packed_i8 = packed.to(torch.int8)
    even = (packed_i8 >> 4).to(torch.int8)
    odd = ((packed_i8 << 4).to(torch.int8) >> 4).to(torch.int8)
    out = torch.empty(packed.shape[0], packed.shape[1] * 2, dtype=torch.int8)
    out[..., ::2] = even
    out[..., 1::2] = odd
    return out


class TestKimiK31Quant(unittest.TestCase):
    def test_mxfp4_to_int4_roundtrip_and_div16_scale(self) -> None:
        # 2 rows, K=64 (group_size=32 -> 2 scale groups per row)
        # Pack nibbles: low=3 (1.5), high=12 (-2.0)
        packed = torch.full((2, 32), (12 << 4) | 3, dtype=torch.uint8)
        # E8M0 scale=127 -> 2^0 = 1.0; scale=128 -> 2^1 = 2.0
        scale = torch.tensor([[127, 128], [127, 127]], dtype=torch.uint8)

        deq = p1.dequantize_mxfp4(packed, scale)
        self.assertEqual(deq.shape, (2, 64))
        self.assertEqual(deq.dtype, torch.float32)

        int4_packed, int4_scale = p1.weight_quant_int4_per_channel(deq)
        self.assertEqual(int4_packed.shape, (2, 32))
        self.assertEqual(int4_packed.dtype, torch.int8)
        self.assertEqual(int4_scale.shape, (2, 1))
        self.assertEqual(int4_scale.dtype, torch.float32)

        # Row 0 absmax = 4.0 (-2.0 * 2.0), Row 1 absmax = 2.0
        expected_scale = torch.tensor([[4.0 / 7.0 / 16.0], [2.0 / 7.0 / 16.0]])
        self.assertTrue(torch.allclose(int4_scale, expected_scale, atol=1e-6))

        # Reconstruct with scale * 16.0 and verify bounded quantization error
        unpacked = _unpack_int4_nibbles(int4_packed).float()
        recon = unpacked * (int4_scale * 16.0)
        max_err = (recon - deq).abs().max().item()
        self.assertLess(max_err, 0.35)

    def test_build_output_config_dual_location_and_indexer_ignore(self) -> None:
        src_cfg = {
            "architectures": ["KimiK31ForConditionalGeneration"],
            "quantization_config": {"quant_method": "compressed-tensors"},
            "text_config": {"hidden_size": 7168, "num_hidden_layers": 93},
        }
        out_cfg = p1.build_output_config(src_cfg)
        self.assertNotIn("quantization_config", out_cfg)
        self.assertIn("compression_config", out_cfg)
        self.assertIn("compression_config", out_cfg["text_config"])
        self.assertEqual(
            out_cfg["compression_config"],
            out_cfg["text_config"]["compression_config"],
        )
        ignore = out_cfg["compression_config"]["ignore"]
        self.assertIn("re:.*self_attn\\.indexer\\..*", ignore)
        self.assertTrue(out_cfg["compression_config"]["mixed_precision"]["experts"]["scale_div_16"])

    def test_dry_run_works_on_cpu_without_cuda(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src_dir = Path(tmp) / "src"
            src_dir.mkdir()
            (src_dir / "config.json").write_text(
                json.dumps({"architectures": ["KimiK31ForConditionalGeneration"]}),
                encoding="utf-8",
            )
            tensors = {
                "language_model.model.layers.1.block_sparse_moe.experts.0.w1.weight_packed": torch.zeros((4, 32), dtype=torch.uint8),
                "language_model.model.layers.1.block_sparse_moe.experts.0.w1.weight_scale": torch.full((4, 2), 127, dtype=torch.uint8),
                "language_model.model.layers.3.self_attn.indexer.wk.weight": torch.zeros((4, 4), dtype=torch.bfloat16),
            }
            save_file(tensors, str(src_dir / "model-00001-of-00001.safetensors"))

            proc = subprocess.run(
                [
                    sys.executable,
                    str(THIS_DIR / "kimi_k31_mxfp4_to_int4.py"),
                    "--input-path",
                    str(src_dir),
                    "--dry-run",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertIn('"mxfp4_expert_packed": 1', proc.stdout)
            self.assertIn('"kept_original": 1', proc.stdout)

    def test_phase2_helpers_and_yaml(self) -> None:
        yaml_path = THIS_DIR / "Kimi-K3.1_best_practice.yaml"
        self.assertTrue(yaml_path.exists())
        cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
        self.assertEqual(cfg["apiversion"], "multimodal_vlm_modelslim_v1")

        # Verify W8A8 projection classifier & INT8 per-channel quantization
        self.assertTrue(p2.is_w8a8_weight("language_model.model.layers.3.self_attn.q_a_proj.weight"))
        self.assertFalse(p2.is_w8a8_weight("language_model.model.layers.3.self_attn.indexer.wk.weight"))

        w = torch.tensor([[1.0, -2.0, 0.5, 0.0], [0.0, 4.0, -4.0, 1.0]], dtype=torch.float32)
        q, scale = p2.quant_int8_per_channel_real(w)
        self.assertEqual(q.dtype, torch.int8)
        self.assertEqual(scale.shape, (2, 1))
        self.assertTrue(torch.allclose(q.float() * scale, w, atol=0.05))

    def test_collect_acts_rejects_non_positive_args(self) -> None:
        from argparse import Namespace

        with self.assertRaises(ValueError):
            calib.cmd_send(Namespace(url="http://127.0.0.1:30000", model="m", num_samples=0, concurrency=4))
        with self.assertRaises(ValueError):
            calib.cmd_send(Namespace(url="http://127.0.0.1:30000", model="m", num_samples=8, concurrency=0))
        with self.assertRaises(ValueError):
            calib.cmd_audit(Namespace(calib_dir=".", num_layers=0, min_rows=512))
        with self.assertRaises(ValueError):
            calib.cmd_audit(Namespace(calib_dir=".", num_layers=93, min_rows=-1))

    def test_phase2_rejects_empty_shard_range(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            in_dir = tmp_dir / "in"
            out_dir = tmp_dir / "out"
            in_dir.mkdir()
            plan_path = tmp_dir / "plan.json"
            plan_path.write_text(json.dumps([[], []]), encoding="utf-8")

            for s_start, s_end in ((2, 2), (1, 3)):
                proc = subprocess.run(
                    [
                        sys.executable,
                        str(THIS_DIR / "quantize_kimi_k31_mixed_w4a8_w8a8.py"),
                        "--input-path",
                        str(in_dir),
                        "--output-path",
                        str(out_dir),
                        "--plan-path",
                        str(plan_path),
                        "--shard-start",
                        str(s_start),
                        "--shard-end",
                        str(s_end),
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertNotEqual(proc.returncode, 0)
                self.assertIn("Invalid shard range", proc.stderr)


if __name__ == "__main__":
    unittest.main()
