# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Kimi-K3.1-Pro uses the K3 MXFP4 storage layout and a separate runtime class."""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from types import SimpleNamespace

from src.models.kimi_k3_adapter import KimiK3Adapter


class KimiK31ProCheckpointAdapter(KimiK3Adapter):
    name = "kimi_k31_pro"
    materialize_on_device = True
    # W4 SSZ stops when no row improves and preserves codes across BF16 rounding.
    ssz_keep_int4_codes = True

    def __init__(self, config, model_dir):
        super().__init__(config)
        # Some releases include AutoConfig but omit both modeling files.
        self.code_dir = Path(os.environ.get("KIMI_K31_CODE_DIR") or model_dir or ".")

    def prepare_config(self, config, world_size):
        for obj in (config, config.text_config):
            if hasattr(obj, "quantization_config"):
                delattr(obj, "quantization_config")
        # The JSON fallback wraps dictionaries. The K3 A_log loader uses a mapping.
        linear = getattr(config.text_config, "linear_attn_config", None)
        if isinstance(linear, SimpleNamespace):
            config.text_config.linear_attn_config = vars(linear)
        config.text_config.ep_size = world_size
        config.text_config.use_cache = False

    def set_runtime_code(self, path):
        self.code_dir = Path(path)

    def copy_artifacts(self, source_dir, output_dir):
        super().copy_artifacts(source_dir, output_dir)
        for filename in ("modeling_kimi_k3.py", "modeling_kimi_linear.py"):
            if self.code_dir != Path(source_dir):
                shutil.copyfile(self.code_dir / filename, Path(output_dir) / filename)

    def adjust_config(self, cfg):
        if (self.code_dir / "modeling_kimi_k3.py").is_file():
            for key in ("AutoModel", "AutoModelForCausalLM", "AutoModelForImageTextToText"):
                cfg.setdefault("auto_map", {})[key] = "modeling_kimi_k3.KimiK31ForConditionalGeneration"
