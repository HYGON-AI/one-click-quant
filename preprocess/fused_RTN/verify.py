"""Post-run verifier for fused RTN packs (slimquant_w4a8).

Copied/adapted from ``preprocess/fused_MOEQuant/verify_packed.py``. Checks:

* index / config / ``quant_method``
* every quantized module has int8 ``weight`` + ``weight_scale``
* shard files exist and every indexed key is present
* ``model-XXXXX-of-YYYYY`` totals match the actual shard count
* every logical source key is covered (quantized or copied verbatim)
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Dict, Optional, Sequence, Set

import torch

logger = logging.getLogger(__name__)

_OF_RE = re.compile(r"^model-\d+-of-(\d+)\.safetensors$")


def _dtype_ok(dt: object, expect_weight_dtype: str) -> bool:
    """Accept INT8 or FP8 E4M3 depending on the pack's ``weight_dtype``."""
    text = str(dt)
    if expect_weight_dtype == "fp8":
        return dt == torch.float8_e4m3fn or any(
            tag in text
            for tag in (
                "float8_e4m3fn",
                "Float8_e4m3fn",
                "F8_E4M3",
                "F8_E4M3FN",
            )
        )
    return dt == torch.int8 or text in ("I8", "int8", "torch.int8")


def verify_packed(
    save_dir: str | Path,
    *,
    source_keys: Optional[Set[str]] = None,
    quantized_modules: Optional[Set[str]] = None,
    require_quant_method: str = "slimquant_w4a8",
    open_shards: bool = True,
    extra_prefixes: Optional[Sequence[str]] = None,
    quantized_weight_keys: Optional[Dict[str, str]] = None,
    expect_weight_dtype: str = "int8",
) -> None:
    root = Path(save_dir)
    index_path = root / "model.safetensors.index.json"
    if not index_path.is_file():
        raise ValueError(f"missing {index_path}")
    index = json.loads(index_path.read_text(encoding="utf-8"))
    weight_map: Dict[str, str] = index.get("weight_map") or {}
    if not weight_map:
        raise ValueError("empty weight_map in model.safetensors.index.json")

    shard_files = sorted(set(weight_map.values()))
    missing_files = [v for v in shard_files if not (root / v).is_file()]
    if missing_files:
        raise ValueError(f"index references missing shards: {missing_files[:5]}")

    of_totals: Set[int] = set()
    named = 0
    for fname in shard_files:
        m = _OF_RE.match(fname)
        if m:
            of_totals.add(int(m.group(1)))
            named += 1
    if of_totals and named == len(shard_files):
        if len(of_totals) > 1:
            raise ValueError(
                f"inconsistent model-*-of-N totals across shards: {sorted(of_totals)}"
            )
        claimed = next(iter(of_totals))
        if claimed != len(shard_files):
            raise ValueError(
                f"shard of-N claims {claimed} files but weight_map references "
                f"{len(shard_files)} distinct shards"
            )

    # ``module -> emitted weight key``. Fused rank-3 experts keep a bare key
    # (``...mlp.experts.gate_up_proj``) with no ``.weight`` suffix.
    module_weight_keys: Dict[str, str] = dict(quantized_weight_keys or {})

    if quantized_modules:
        bad: list[str] = []
        for mod in quantized_modules:
            weight = module_weight_keys.get(mod, f"{mod}.weight")
            scale = f"{mod}.weight_scale"
            if weight not in weight_map:
                bad.append(f"{mod}: missing weight")
            elif scale not in weight_map:
                bad.append(f"{mod}: weight present but weight_scale missing")
        if bad:
            raise ValueError(
                f"quantized module key check failed ({len(bad)}/{len(quantized_modules)}): "
                f"{bad[:5]}"
            )

    config_path = root / "config.json"
    if not config_path.is_file():
        raise ValueError(f"missing {config_path}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    qcfg = config.get("quantization_config") or config.get("compression_config") or {}
    method = qcfg.get("quant_method")
    if method != require_quant_method:
        raise ValueError(f"quant_method={method!r}, expected {require_quant_method!r}")
    if qcfg.get("activation_scheme") not in (None, "dynamic"):
        raise ValueError(
            f"activation_scheme={qcfg.get('activation_scheme')!r}, expected 'dynamic'"
        )
    text_qcfg = (config.get("text_config") or {}).get(
        "quantization_config"
    ) or (config.get("text_config") or {}).get("compression_config") or {}
    if text_qcfg and text_qcfg.get("quant_method") != require_quant_method:
        raise ValueError(
            "text_config.quantization_config disagrees with the top-level "
            f"quant_method ({text_qcfg.get('quant_method')!r})"
        )

    if open_shards:
        from safetensors import safe_open

        by_file: Dict[str, list[str]] = {}
        for key, fname in weight_map.items():
            by_file.setdefault(fname, []).append(key)
        dtype_bad: list[str] = []
        for fname, keys in by_file.items():
            path = root / fname
            with safe_open(path, framework="pt", device="cpu") as handle:
                present = set(handle.keys())
                missing = [k for k in keys if k not in present]
                if missing:
                    raise ValueError(f"shard {fname} missing indexed keys: {missing[:5]}")
                if quantized_modules:
                    for key in keys:
                        mod = key[: -len(".weight")] if key.endswith(".weight") else key
                        if mod not in quantized_modules:
                            continue
                        # Skip scale tensors; only check packed weight keys.
                        if key.endswith(".weight_scale"):
                            continue
                        dt = handle.get_slice(key).get_dtype()
                        if not _dtype_ok(dt, str(expect_weight_dtype or "int8")):
                            dtype_bad.append(f"{key}: dtype={dt}")
                        if expect_weight_dtype == "fp8":
                            view = handle.get_slice(key)
                            shape = view.get_shape()
                            if len(shape) == 2:
                                tiles = (view[i:i + 256, :] for i in range(0, shape[0], 256))
                            elif len(shape) == 3:
                                tiles = (view[e, i:i + 256, :] for e in range(shape[0])
                                         for i in range(0, shape[1], 256))
                            else:
                                raise ValueError(f"unsupported FP8 weight rank: {key}")
                            if any(not torch.isfinite(tile.float()).all() for tile in tiles):
                                raise ValueError(f"nonfinite FP8 weight: {key}")
                for key in keys:
                    if not key.endswith(".weight_scale"):
                        continue
                    mod = key[:-len(".weight_scale")]
                    if not quantized_modules or mod not in quantized_modules:
                        continue
                    scale = handle.get_tensor(key)
                    weight_key = module_weight_keys.get(mod, mod + ".weight")
                    with safe_open(root / weight_map[weight_key], framework="pt", device="cpu") as weights:
                        shape = weights.get_slice(weight_key).get_shape()
                    if tuple(scale.shape) != tuple(shape[:-1]) + (1,):
                        raise ValueError(f"invalid per-channel scale shape: {key}")
                    if not torch.isfinite(scale).all() or not (scale > 0).all():
                        raise ValueError(f"invalid scale values: {key}")
        if dtype_bad:
            expect = "float8_e4m3fn" if expect_weight_dtype == "fp8" else "int8"
            raise ValueError(
                f"quantized weight must be {expect} "
                f"({len(dtype_bad)} bad): {dtype_bad[:5]}"
            )

    if source_keys is not None:
        qmods = quantized_modules or set()
        uncovered = []
        for key in source_keys:
            if key in weight_map:
                continue
            if key.endswith(".weight") and key[: -len(".weight")] in qmods:
                continue
            if key in qmods:
                # Bare fused expert key packed under its own name.
                continue
            if key.endswith("_scale_inv"):
                continue
            uncovered.append(key)
        if uncovered:
            raise ValueError(
                f"weight_map missing {len(uncovered)} source keys "
                f"(e.g. {uncovered[:5]})"
            )

        prefixes = tuple(extra_prefixes or ())
        if prefixes:
            missing_extras = [
                k
                for k in source_keys
                if any(k.startswith(p) for p in prefixes) and k not in weight_map
            ]
            missing_extras = [
                k
                for k in missing_extras
                if not k.endswith("_scale_inv") and not k.endswith(".weight_scale")
            ]
            if missing_extras:
                raise ValueError(
                    f"extra prefix keys missing from pack ({len(missing_extras)}): "
                    f"{missing_extras[:5]}"
                )

    logger.info(
        "verify_packed OK: %s keys, quant_method=%s, shards=%s, quantized_modules=%s",
        len(weight_map),
        method,
        len(shard_files),
        len(quantized_modules or ()),
    )
