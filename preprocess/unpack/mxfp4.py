# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Streaming MXFP4 to BF16 checkpoint unpack for Kimi-K3/K3.1."""

from __future__ import annotations

import gc
import hashlib
import json
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import torch
from loguru import logger
from safetensors import safe_open
from safetensors.torch import save_file

_MXFP4_BLOCK_SIZE = 32
_E8M0_BIAS = 127
_E2M1_LUT = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def unpack_fp4_from_uint8(packed: torch.Tensor) -> torch.Tensor:
    """Decode two E2M1 FP4 values stored in each uint8 byte."""
    if packed.dtype != torch.uint8:
        raise ValueError(f"MXFP4 weight_packed must use uint8, got {packed.dtype}.")
    if packed.ndim != 2 or packed.shape[-1] == 0:
        raise ValueError(
            "MXFP4 weight_packed must be a non-empty 2D tensor, "
            f"got {tuple(packed.shape)}."
        )
    low = packed & 0x0F
    high = (packed >> 4) & 0x0F
    nibbles = torch.stack((low, high), dim=-1).reshape(
        packed.shape[0], packed.shape[1] * 2
    )
    lut = torch.tensor(_E2M1_LUT, device=packed.device, dtype=torch.float32)
    sign = 1.0 - 2.0 * ((nibbles >> 3) & 1).to(torch.float32)
    return sign * lut[(nibbles & 0x07).long()]


def dequantize_weight_from_mxfp4(
    packed: torch.Tensor,
    scale: torch.Tensor,
    *,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Dequantize compressed-tensors MXFP4 ``[N,K/2]`` to ``[N,K]``."""
    values = unpack_fp4_from_uint8(packed)
    while scale.ndim > 2 and scale.shape[-1] == 1:
        scale = scale.squeeze(-1)
    if scale.dtype != torch.uint8:
        raise ValueError(f"MXFP4 weight_scale must use uint8, got {scale.dtype}.")
    if scale.ndim != 2:
        raise ValueError(f"MXFP4 weight_scale must be 2D, got {tuple(scale.shape)}.")
    rows, cols = values.shape
    if cols % _MXFP4_BLOCK_SIZE:
        raise ValueError(
            f"MXFP4 input dimension ({cols}) must be divisible by "
            f"{_MXFP4_BLOCK_SIZE}."
        )
    expected = (rows, cols // _MXFP4_BLOCK_SIZE)
    if tuple(scale.shape) != expected:
        raise ValueError(
            f"MXFP4 weight_scale must have shape {expected}, got {tuple(scale.shape)}."
        )
    decoded_scale = torch.exp2(scale.to(torch.float32) - _E8M0_BIAS)
    values.mul_(decoded_scale.repeat_interleave(_MXFP4_BLOCK_SIZE, dim=-1))
    return values.to(dtype)


def _load_weight_map(model_dir: Path) -> Dict[str, str]:
    index = model_dir / "model.safetensors.index.json"
    if index.is_file():
        payload = json.loads(index.read_text(encoding="utf-8"))
        return dict(payload.get("weight_map") or {})
    single = model_dir / "model.safetensors"
    if single.is_file():
        with safe_open(single, framework="pt", device="cpu") as handle:
            return {key: single.name for key in handle.keys()}
    raise FileNotFoundError(f"missing safetensors index/model under {model_dir}")


def model_needs_mxfp4_unpack(model_dir: str | Path) -> bool:
    """Return whether a checkpoint contains physical ``weight_packed`` tensors."""
    try:
        return any(key.endswith(".weight_packed") for key in _load_weight_map(Path(model_dir)))
    except FileNotFoundError:
        return False


def _copy_sidecars(src: Path, dst: Path) -> None:
    for item in src.iterdir():
        if item.name.startswith(".") or item.suffix == ".safetensors":
            continue
        if item.name == "model.safetensors.index.json":
            continue
        if item.is_file():
            shutil.copy2(item, dst / item.name)


def _header_nbytes(path: Path) -> int:
    from preprocess.io import _safetensors_header_nbytes

    return _safetensors_header_nbytes(path)


def _source_fingerprint(src: Path, shards) -> str:
    """Fingerprint the source metadata and the shard files used by this index."""
    if not (src / "config.json").is_file():
        raise FileNotFoundError(f"MXFP4 source config missing: {src / 'config.json'}")
    sidecars = (
        p for p in src.iterdir()
        if p.is_file() and not p.name.startswith(".") and p.suffix != ".safetensors"
    )
    files = sorted({*sidecars, *(src / name for name in shards)})
    identity = []
    for path in files:
        stat = path.stat()
        record = [str(path.relative_to(src)), stat.st_size, stat.st_mtime_ns,
                  stat.st_ctime_ns, stat.st_dev, stat.st_ino]
        if path.name in ("config.json", "model.safetensors.index.json"):
            record.append(hashlib.sha256(path.read_bytes()).hexdigest())
        identity.append(record)
    return hashlib.sha256(json.dumps(identity).encode("utf-8")).hexdigest()


def _staging_reusable(dst: Path, src: Path, source_fingerprint: str) -> bool:
    """Trust a completed staging checkpoint only while its inputs and parts match."""
    marker_path = dst / "UNPACK_MXFP4_DONE.json"
    index_path = dst / "model.safetensors.index.json"
    if not marker_path.is_file() or not index_path.is_file() or not (dst / "config.json").is_file():
        return False
    try:
        marker = json.loads(marker_path.read_text(encoding="utf-8"))
        index_bytes = index_path.read_bytes()
        output_index = json.loads(index_bytes)
        shards = sorted(set(output_index["weight_map"].values()))
        saved_sizes = marker.get("output_shards")
        if (
            marker.get("status") != "ok"
            or marker.get("source") != str(src)
            or marker.get("source_fingerprint") != source_fingerprint
            or marker.get("output_index_sha256") != hashlib.sha256(index_bytes).hexdigest()
            or not isinstance(saved_sizes, dict)
            or sorted(saved_sizes) != shards
        ):
            return False
        return all(
            (dst / name).is_file() and (dst / name).stat().st_size == saved_sizes[name]
            for name in shards
        )
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return False


def unpack_mxfp4_checkpoint(
    src_dir: str | Path,
    dst_dir: str | Path,
    *,
    batch_packs: int = 48,
) -> Path:
    """Stream MXFP4 expert packs to a BF16 staging checkpoint.

    Packed tensors are expanded in small batches and written to ``*.uXXX``
    safetensors parts, so a whole Kimi checkpoint is never resident in RAM.
    Non-packed tensors are copied without changing their dtype or value.
    """
    src = Path(src_dir).resolve()
    dst = Path(dst_dir).resolve()
    if src == dst or src in dst.parents or dst in src.parents:
        raise ValueError(
            "unpack_mxfp4_checkpoint: source and staging directories must not overlap "
            f"({src} and {dst})"
        )
    index_path = src / "model.safetensors.index.json"
    if index_path.is_file():
        index = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map: Dict[str, str] = dict(index.get("weight_map") or {})
    else:
        weight_map = _load_weight_map(src)
        index = {"metadata": {}, "weight_map": weight_map}
    by_shard: Dict[str, List[str]] = defaultdict(list)
    for name, shard in weight_map.items():
        by_shard[shard].append(name)

    for shard in by_shard:
        if not (src / shard).is_file():
            raise FileNotFoundError(f"MXFP4 source shard missing: {src / shard}")
    source_fingerprint = _source_fingerprint(src, by_shard)
    if _staging_reusable(dst, src, source_fingerprint):
        logger.info("MXFP4 unpack: reuse existing staging {}", dst)
        return dst
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)
    _copy_sidecars(src, dst)

    new_weight_map: Dict[str, str] = {}
    total_unpacked = 0
    shards = sorted(by_shard)
    logger.info("MXFP4 unpack: %s shards %s -> %s", len(shards), src, dst)

    for shard_index, shard in enumerate(shards, start=1):
        source_shard = src / shard
        keys = by_shard[shard]
        packed_modules = {
            key[: -len(".weight_packed")]
            for key in keys
            if key.endswith(".weight_packed")
        }
        if not packed_modules:
            shutil.copy2(source_shard, dst / shard)
            new_weight_map.update({key: shard for key in keys})
            logger.info("[%s/%s] copied %s", shard_index, len(shards), shard)
            continue

        part_index = 0
        batch: Dict[str, torch.Tensor] = {}
        packs_in_batch = 0

        def flush_batch() -> None:
            nonlocal part_index, packs_in_batch, batch
            if not batch:
                return
            output_name = f"{Path(shard).stem}.u{part_index:03d}.safetensors"
            save_file(batch, str(dst / output_name))
            new_weight_map.update({key: output_name for key in batch})
            logger.info(
                "[%s/%s] wrote %s (%s tensors, %s MXFP4 packs)",
                shard_index, len(shards), output_name, len(batch), packs_in_batch,
            )
            part_index += 1
            packs_in_batch = 0
            batch = {}
            gc.collect()

        with safe_open(source_shard, framework="pt", device="cpu") as handle:
            local_keys = set(handle.keys())
            # Keep ordinary tensors and drop the physical pack/scale pair.
            for key in keys:
                if key.endswith(".weight_packed"):
                    continue
                if key.endswith(".weight_scale") and key[: -len(".weight_scale")] in packed_modules:
                    continue
                if key not in local_keys:
                    raise KeyError(f"{key} listed in index but absent from {source_shard}")
                batch[key] = handle.get_tensor(key)
                if len(batch) >= 256:
                    flush_batch()

            for packed_key in keys:
                if not packed_key.endswith(".weight_packed"):
                    continue
                module = packed_key[: -len(".weight_packed")]
                scale_key = f"{module}.weight_scale"
                if packed_key not in local_keys or scale_key not in local_keys:
                    raise KeyError(
                        f"MXFP4 pair for {module} must contain {packed_key} and {scale_key} "
                        f"in {source_shard}"
                    )
                unpacked = dequantize_weight_from_mxfp4(
                    handle.get_tensor(packed_key), handle.get_tensor(scale_key)
                ).contiguous()
                batch[f"{module}.weight"] = unpacked
                packs_in_batch += 1
                total_unpacked += 1
                if packs_in_batch >= max(1, int(batch_packs)):
                    flush_batch()
            flush_batch()

    cfg_path = src / "config.json"
    if cfg_path.is_file():
        config = json.loads(cfg_path.read_text(encoding="utf-8"))
        config.pop("compression_config", None)
        config.pop("quantization_config", None)
        if isinstance(config.get("text_config"), dict):
            config["text_config"] = dict(config["text_config"])
            config["text_config"].pop("compression_config", None)
            config["text_config"].pop("quantization_config", None)
        config["kimi_mxfp4_unpacked"] = True
        (dst / "config.json").write_text(
            json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )

    total_size = sum(_header_nbytes(dst / name) for name in sorted(set(new_weight_map.values())))
    output_index = {
        "metadata": {**(index.get("metadata") or {}), "total_size": total_size},
        "weight_map": new_weight_map,
    }
    index_bytes = (json.dumps(output_index, indent=2) + "\n").encode("utf-8")
    (dst / "model.safetensors.index.json").write_bytes(index_bytes)
    output_shards = {
        name: (dst / name).stat().st_size for name in sorted(set(new_weight_map.values()))
    }
    if _source_fingerprint(src, by_shard) != source_fingerprint:
        raise RuntimeError("MXFP4 source checkpoint changed during unpack; rerun to rebuild staging")
    (dst / "UNPACK_MXFP4_DONE.json").write_text(
        json.dumps(
            {
                "status": "ok", "source": str(src),
                "source_fingerprint": source_fingerprint,
                "output_index_sha256": hashlib.sha256(index_bytes).hexdigest(),
                "output_shards": output_shards,
                "unpacked_modules": total_unpacked,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    logger.info("MXFP4 unpack finished: %s modules -> %s", total_unpacked, dst)
    return dst
