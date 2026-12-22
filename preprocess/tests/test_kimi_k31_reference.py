# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Check the published Kimi 1218-01 command without launching workers or loading weights."""

import hashlib
import json
import os
from pathlib import Path
import subprocess

import yaml

from preprocess.fused_RTN.cli import build_parser
from preprocess.online.data import input_identity, load_samples


def test_reference_command_and_calibration(tmp_path):
    repo = Path(__file__).resolve().parents[2]
    example = repo / "examples" / "kimi" / "kimi-k31-pro"
    model = tmp_path / "source model"
    model.mkdir()
    (model / "config.json").write_text("{}")
    (model / "configuration_kimi_k3.py").write_text("# from the source model")
    launcher = tmp_path / "torchrun"
    launcher.write_text("""#!/usr/bin/env bash
set -eu
test -s "$KIMI_K31_CODE_DIR/configuration_kimi_k3.py"
test -s "$KIMI_K31_CODE_DIR/modeling_kimi_linear.py"
test -s "$KIMI_K31_CODE_DIR/modeling_kimi_k3.py"
printf '%s\\0' "$PWD" "$@"
""")
    launcher.chmod(0o755)
    args = subprocess.check_output(
        ["bash", str(example / "run_kimi-k31-pro.sh"), "--model", model.name,
         "--save-dir", "output pack", "--max-layers", "4"],
        cwd=tmp_path,
        env={**os.environ, "PATH": str(tmp_path) + os.pathsep + os.environ["PATH"],
             "TMPDIR": str(tmp_path)},
    ).decode().rstrip("\0").split("\0")
    assert Path(args[0]).samefile(repo)
    assert args[1:5] == ["--standalone", "--nproc-per-node=8", "-m", "preprocess.fused_RTN"]
    ns = build_parser().parse_args(args[5:])
    assert Path(ns.model) == model and Path(ns.save_dir) == tmp_path / "output pack"
    assert ns.resume and ns.no_quarot and ns.round_scale_bf16
    assert (ns.bits, ns.activation_bits, ns.pack_format) == (4, 8, "slimquant")
    assert (ns.ep_layout, ns.backend, ns.max_layers, ns.layer_budget_gb) == ("expert", "gloo", 4, 80)
    assert (ns.calib_max_samples, ns.calib_max_length, ns.calib_max_tokens,
            ns.calib_max_bytes) == (32, 1024, 1024, 2147483648)
    rules = json.dumps([ns.ignore, ns.force_int8]).encode()
    assert hashlib.sha256(rules).hexdigest() == "90c057ce7a1e8f25e25222f75ddc6f23708548c66065dd339d73ec07a3276376"
    recipe = yaml.safe_load(Path(ns.preprocess_recipe).read_text())
    assert recipe["transforms"] == ["flex_awq_ssz", "flex_smooth_quant"]
    assert recipe["weight_quantization"] == {"methods": {4: "ssz", 8: "rtn"}, "ssz_step": 10}
    recipe_hash = hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()
    assert recipe_hash == "f4a0b6dc486f863b33934855983688cc51fb3b25a3aa4a7fca25a283fa29cf05"
    samples = load_samples(ns.calib_data, ns.model, max_samples=ns.calib_max_samples,
                           max_length=ns.calib_max_length)
    identity = input_identity(samples, ns.calib_data)
    assert (identity["samples"], identity["tokens"]) == (32, 32768)
    assert identity["tokenized_sha256"] == "65187414b44b672e5e272ad88e5b8066524e60a3cd41b2669c3161f802443d85"
    assert not Path(ns.calib_model_code).exists()
