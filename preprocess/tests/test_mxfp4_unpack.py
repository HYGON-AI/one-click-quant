# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for the Kimi MXFP4 staging unpack."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from preprocess.unpack.mxfp4 import (
    dequantize_weight_from_mxfp4,
    model_needs_mxfp4_unpack,
    unpack_mxfp4_checkpoint,
)


class MxFp4UnpackTests(unittest.TestCase):
    def test_overlapping_source_and_staging_are_rejected_before_deletion(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "source"
            src.mkdir()
            sentinel = src / "keep.txt"
            sentinel.write_text("original")
            for dst in (src.parent, src / "staging"):
                with self.assertRaisesRegex(ValueError, "must not overlap"):
                    unpack_mxfp4_checkpoint(src, dst)
                self.assertEqual(sentinel.read_text(), "original")

    def test_dequant_shape_and_values(self):
        # One 32-value block; its first four values are 0, +0.5, +1, +1.5.
        packed = torch.tensor([[0x10, 0x32] + [0] * 14], dtype=torch.uint8)
        scale = torch.tensor([[127]], dtype=torch.uint8)
        out = dequantize_weight_from_mxfp4(packed, scale)
        self.assertEqual(tuple(out.shape), (1, 32))
        self.assertEqual(out.dtype, torch.bfloat16)
        self.assertEqual(out.float().tolist(), [[0.0, 0.5, 1.0, 1.5] + [0.0] * 28])

    def test_stream_unpack_rewrites_index_and_preserves_buffers(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src, dst = root / "src", root / "dst"
            src.mkdir()
            shard = "model-00001-of-00001.safetensors"
            save_file(
                {
                    "layer.experts.0.w1.weight_packed": torch.tensor(
                        [[0x10, 0x32] + [0] * 14], dtype=torch.uint8
                    ),
                    "layer.experts.0.w1.weight_scale": torch.tensor(
                        [[127]], dtype=torch.uint8
                    ),
                    "buffer": torch.tensor([1, 2], dtype=torch.int32),
                },
                str(src / shard),
            )
            (src / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {
                    "layer.experts.0.w1.weight_packed": shard,
                    "layer.experts.0.w1.weight_scale": shard,
                    "buffer": shard,
                }}),
                encoding="utf-8",
            )
            (src / "config.json").write_text(
                json.dumps({"model_type": "kimi_k31", "quantization_config": {"x": 1}}),
                encoding="utf-8",
            )

            self.assertTrue(model_needs_mxfp4_unpack(src))
            unpack_mxfp4_checkpoint(src, dst, batch_packs=1)
            index = json.loads((dst / "model.safetensors.index.json").read_text())
            weights = index["weight_map"]
            self.assertIn("layer.experts.0.w1.weight", weights)
            self.assertNotIn("layer.experts.0.w1.weight_packed", weights)
            with safe_open(dst / weights["layer.experts.0.w1.weight"], framework="pt") as handle:
                self.assertEqual(handle.get_tensor("layer.experts.0.w1.weight").dtype, torch.bfloat16)
            with safe_open(dst / weights["buffer"], framework="pt") as handle:
                self.assertEqual(handle.get_tensor("buffer").dtype, torch.int32)
            config = json.loads((dst / "config.json").read_text())
            self.assertNotIn("quantization_config", config)
            self.assertTrue(config["kimi_mxfp4_unpacked"])

            marker = json.loads((dst / "UNPACK_MXFP4_DONE.json").read_text())
            self.assertTrue(marker["source_fingerprint"])
            output_part = dst / weights["buffer"]
            original_mtime = output_part.stat().st_mtime_ns
            unpack_mxfp4_checkpoint(src, dst)
            self.assertEqual(output_part.stat().st_mtime_ns, original_mtime)

            # Replacing a source shard must rebuild the staging checkpoint.
            source_mtime = (src / shard).stat().st_mtime_ns
            save_file(
                {
                    "layer.experts.0.w1.weight_packed": torch.tensor(
                        [[0x10, 0x32] + [0] * 14], dtype=torch.uint8
                    ),
                    "layer.experts.0.w1.weight_scale": torch.tensor([[127]], dtype=torch.uint8),
                    "buffer": torch.tensor([7, 8], dtype=torch.int32),
                },
                str(src / shard),
            )
            os.utime(src / shard, ns=(source_mtime + 1_000_000_000,) * 2)
            unpack_mxfp4_checkpoint(src, dst)
            changed_index = json.loads((dst / "model.safetensors.index.json").read_text())
            with safe_open(dst / changed_index["weight_map"]["buffer"], framework="pt") as handle:
                self.assertEqual(handle.get_tensor("buffer").tolist(), [7, 8])

            # A missing output part invalidates an otherwise complete marker.
            missing = dst / changed_index["weight_map"]["buffer"]
            missing.unlink()
            unpack_mxfp4_checkpoint(src, dst)
            self.assertTrue(missing.is_file())


if __name__ == "__main__":
    unittest.main()
