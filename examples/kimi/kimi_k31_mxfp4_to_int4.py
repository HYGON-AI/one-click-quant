# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""
Convert Kimi-K3.1-Pro MXFP4 expert weights to INT4 (per-channel symmetric, nibble-packed).

MXFP4 format (compressed-tensors mxfp4-pack-quantized):
  - Scale (E8M0 exponent): uint8 -> scale_float = 2^(value - 127)
  - Data (FP4 E2M1): nibble-packed uint8, values in {0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6}
  - group_size=32 along K dimension

Output INT4 format:
  - Per-channel symmetric INT4, nibble-pair packed into int8
  - scale = abs_max / 7.0 / 16.0 (matching slimquant_w4a8 convention)
  - weight: packed int8 (N, K//2), weight_scale: float32 (N, 1)
  - Dual-location compression_config (root + text_config) with self_attn.indexer.*
    and HF/SGLang dual-prefix ignore rules.

Usage:
  # Single-node full conversion:
  python kimi_k31_mxfp4_to_int4.py --input-path ./Kimi-K3.1-Pro --output-path ./Kimi-K3.1-Pro-INT4

  # Multi-node shard-sliced workers + finalize:
  python kimi_k31_mxfp4_to_int4.py --input-path ./Kimi-K3.1-Pro --output-path ./Kimi-K3.1-Pro-INT4 --shard-start 0 --shard-end 24 -j 8 --skip-finalize
  python kimi_k31_mxfp4_to_int4.py --input-path ./Kimi-K3.1-Pro --output-path ./Kimi-K3.1-Pro-INT4 --finalize-only
"""

from __future__ import annotations

import json
import os
import re
import shutil
import struct
from argparse import ArgumentParser
from glob import glob
from multiprocessing import Manager
from pathlib import Path

import torch
import torch.multiprocessing as mp
from safetensors import safe_open
from safetensors.torch import load as st_load
from safetensors.torch import save as st_save
from tqdm import tqdm


# ============================================================
# FP4 E2M1 lookup table
# ============================================================
_E2M1_FLOAT = torch.tensor(
    [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ],
    dtype=torch.float32,
)


# ============================================================
# MXFP4 dequantization
# ============================================================

def unpack_fp4_e2m1(packed: torch.Tensor) -> torch.Tensor:
    """Unpack nibble-paired uint8 (N, K//2) into FP32 (N, K) using E2M1 LUT."""
    n, k_half = packed.shape
    k = k_half * 2

    packed_flat = packed.flatten().to(torch.int32)
    low = packed_flat & 0x0F
    high = (packed_flat >> 4) & 0x0F
    indices = torch.stack([low, high], dim=1).flatten()

    table = _E2M1_FLOAT.to(device=packed.device)
    return table[indices].reshape(n, k).to(torch.float32)


def decode_mxfp_scale(scale_uint8: torch.Tensor) -> torch.Tensor:
    """Decode E8M0 exponent scale to float32: 2^(value - 127)."""
    scale_exp = scale_uint8.to(torch.int32) - 127
    return (2.0 ** scale_exp.float()).to(torch.float32)


def dequantize_mxfp4(packed: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Dequantize MXFP4 weight (N, K//2) + E8M0 scale (N, K//32) to float32 (N, K)."""
    values = unpack_fp4_e2m1(packed)
    scale_f = decode_mxfp_scale(scale)
    scale_expanded = scale_f.repeat_interleave(32, dim=1)
    return values * scale_expanded


# ============================================================
# INT4 quantization (matching slimquant_w4a8 convention)
# ============================================================

def weight_quant_int4_per_channel(
    tensor: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Per-channel symmetric INT4 quantization with nibble-pair packing.

    scale = abs_max / 7.0 / 16.0
    The /16 compensates for INT4 -> INT8 high 4-bit * 16 in the slimquant_w4a8 kernel.
    """
    _, k = tensor.shape
    if k % 2 != 0:
        raise ValueError(f"INT4 packing requires even K dimension, got {k}")

    qmax = 7.0
    abs_max = torch.abs(tensor).max(dim=1, keepdim=True)[0].clamp(min=1e-12)
    scale = (abs_max / qmax) / 16.0

    quantized = torch.round(tensor / (scale * 16.0))
    quantized = torch.clamp(quantized, -8, 7).to(torch.int8)

    unsigned = quantized.to(torch.uint8)
    even = unsigned[..., ::2]
    odd = unsigned[..., 1::2]
    packed = ((even << 4) | (odd & 0x0F)).to(torch.int8)

    scale_f32 = scale.to(torch.float32)
    if not torch.isfinite(scale_f32).all() or not (scale_f32 > 0).all():
        raise RuntimeError("Invalid INT4 scale detected (NaN, Inf, or <= 0)")

    return packed.contiguous(), scale_f32.contiguous()


# ============================================================
# Weight classification
# ============================================================

EXPERT_PACKED_RE = re.compile(
    r".*block_sparse_moe\.experts\.\d+\.(w1|w2|w3)\.weight_packed$"
)
EXPERT_SCALE_RE = re.compile(
    r".*block_sparse_moe\.experts\.\d+\.(w1|w2|w3)\.weight_scale$"
)


def is_expert_packed(name: str) -> bool:
    return EXPERT_PACKED_RE.match(name) is not None


def is_expert_scale(name: str) -> bool:
    return EXPERT_SCALE_RE.match(name) is not None


def get_expert_base_name(packed_name: str) -> str:
    return packed_name.replace("weight_packed", "weight")


def get_expert_scale_name(packed_name: str) -> str:
    return packed_name.replace("weight_packed", "weight_scale")


# ============================================================
# Safetensors header inspection & asset copying
# ============================================================

def read_safetensors_header(file_path: Path) -> tuple[dict, int]:
    """Read safetensors JSON header and validate physical file length."""
    file_size = file_path.stat().st_size
    if file_size < 8:
        raise ValueError(f"Corrupted safetensors file (too small): {file_path}")
    with open(file_path, "rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        if 8 + header_len > file_size:
            raise ValueError(f"Corrupted safetensors header length in {file_path}")
        header = json.loads(f.read(header_len).decode("utf-8"))
    tensor_bytes = 0
    max_end = 0
    for key, meta in header.items():
        if key == "__metadata__":
            continue
        start, end = meta["data_offsets"]
        tensor_bytes += end - start
        if end > max_end:
            max_end = end
    if 8 + header_len + max_end != file_size:
        raise ValueError(
            f"Safetensors size mismatch in {file_path}: "
            f"header+payload={8 + header_len + max_end} vs file_size={file_size}"
        )
    return header, tensor_bytes


def copy_model_assets(src_dir: Path, dst_dir: Path) -> None:
    """Copy all non-safetensor assets (including tiktoken.model and LICENSE) to output dir."""
    allowed_suffixes = {".json", ".py", ".md", ".jinja", ".txt", ".model"}
    allowed_names = {"__init__.py", ".gitattributes", "LICENSE"}
    for entry in src_dir.iterdir():
        if entry.is_dir():
            continue
        if entry.suffix == ".safetensors":
            continue
        if entry.suffix in allowed_suffixes or entry.name in allowed_names:
            shutil.copy2(entry, dst_dir / entry.name)


# ============================================================
# Parallel shard processing
# ============================================================

def worker_process_shard(
    rank: int,
    world_size: int,
    safetensor_files: list[str],
    output_dir: str,
    shared_stats,
    skip_existing: bool,
):
    """Process a subset of safetensor shards on one GPU."""
    device = f"cuda:{rank}"
    torch.cuda.set_device(device)

    local_files = safetensor_files[rank::world_size]
    local_stats: dict[str, int] = {}

    for safetensor_file in tqdm(local_files, position=rank, desc=f"GPU {rank}"):
        file_name = os.path.basename(safetensor_file)
        dst_file = Path(output_dir) / file_name

        if skip_existing and dst_file.exists() and dst_file.stat().st_size > 0:
            try:
                read_safetensors_header(dst_file)
                local_stats["skipped_existing"] = local_stats.get("skipped_existing", 0) + 1
                continue
            except Exception:
                pass

        with open(safetensor_file, "rb") as f:
            raw_in = f.read()
        state_dict = st_load(raw_in)
        del raw_in
        new_state_dict = {}

        expert_pairs: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        keys_to_remove: set[str] = set()

        for weight_name, weight in state_dict.items():
            if is_expert_packed(weight_name):
                scale_name = weight_name.replace("weight_packed", "weight_scale")
                if scale_name not in state_dict:
                    raise KeyError(
                        f"Missing matching weight_scale {scale_name} in {file_name}"
                    )
                expert_pairs[weight_name] = (weight, state_dict[scale_name])
                keys_to_remove.add(weight_name)
                keys_to_remove.add(scale_name)

        for packed_name, (packed, scale_uint8) in expert_pairs.items():
            packed_gpu = packed.to(device)
            scale_uint8_gpu = scale_uint8.to(device)

            weight_fp32 = dequantize_mxfp4(packed_gpu, scale_uint8_gpu)
            int4_packed, int4_scale = weight_quant_int4_per_channel(weight_fp32)

            base_name = get_expert_base_name(packed_name)
            scale_name = get_expert_scale_name(packed_name)

            new_state_dict[base_name] = int4_packed.cpu()
            new_state_dict[scale_name] = int4_scale.cpu()

            local_stats["quantized_int4"] = local_stats.get("quantized_int4", 0) + 1
            del packed_gpu, scale_uint8_gpu, weight_fp32, int4_packed, int4_scale

        for weight_name, weight in state_dict.items():
            if weight_name in keys_to_remove:
                continue
            if weight.is_floating_point() and not torch.isfinite(weight).all():
                raise RuntimeError(f"Non-finite value in source tensor {weight_name}")
            new_state_dict[weight_name] = weight
            local_stats["kept_non_expert"] = local_stats.get("kept_non_expert", 0) + 1

        tmp_file = Path(output_dir) / f".{file_name}.tmp.{os.getpid()}"
        raw_out = st_save(new_state_dict)
        del state_dict, new_state_dict, expert_pairs
        with open(tmp_file, "wb", buffering=16 * 1024 * 1024) as f:
            f.write(raw_out)
        del raw_out
        os.replace(tmp_file, dst_file)

        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()

    shared_stats[rank] = local_stats


# ============================================================
# Config & index finalize
# ============================================================

def build_compression_config() -> dict:
    """Build complete compression_config with indexer protection and HF/SGLang dual-prefix ignore."""
    return {
        "quant_method": "slimquant_w4a8",
        "activation_scheme": "dynamic",
        "mixed_precision": {
            "experts": {
                "weight_bits": 4,
                "format": "pack-int4-nibble",
                "scope": "per_channel",
                "scale_div_16": True,
                "modules": [
                    "language_model.model.layers.*.block_sparse_moe.experts.*.w1",
                    "language_model.model.layers.*.block_sparse_moe.experts.*.w2",
                    "language_model.model.layers.*.block_sparse_moe.experts.*.w3",
                    "model.layers.*.mlp.experts.*.w1",
                    "model.layers.*.mlp.experts.*.w2",
                    "model.layers.*.mlp.experts.*.w3",
                ],
            }
        },
        "ignore": [
            "lm_head",
            "re:.*lm_head.*",
            "re:.*embed_tokens.*",
            "re:.*vision_tower.*",
            "re:.*mm_projector.*",
            "re:.*self_attn\\.indexer\\..*",
            "re:.*self_attn.*",
            "re:.*shared_experts.*",
            "re:.*routed_expert_(up|down)_proj.*",
            "re:.*block_sparse_moe\\.gate$",
            "re:.*\\.mlp\\.gate$",
            "re:.*layers\\.0\\.mlp\\..*",
            "re:.*mlp\\.(gate|up|gate_up|down)_proj.*",
            "re:.*_conv1d.*",
            "re:.*_res_proj.*",
        ],
    }


def build_output_config(src_config: dict) -> dict:
    """Replace MXFP4 quantization_config with dual-location slimquant_w4a8 compression_config."""
    config = json.loads(json.dumps(src_config))
    config.pop("quantization_config", None)
    config.pop("compression_config", None)

    comp_cfg = build_compression_config()
    if "text_config" in config and isinstance(config["text_config"], dict):
        config["text_config"].pop("quantization_config", None)
        config["text_config"].pop("compression_config", None)
        config["text_config"]["compression_config"] = json.loads(json.dumps(comp_cfg))
    config["compression_config"] = comp_cfg
    return config


def merge_stats(stats_by_rank: dict) -> dict:
    merged: dict[str, int] = {}
    for stats in stats_by_rank.values():
        for key, value in stats.items():
            merged[key] = merged.get(key, 0) + value
    return merged


def finalize_output(src_dir: Path, dst_dir: Path, expected_shards: list[str]) -> None:
    """Verify all output shards, assemble index.json and config.json, copy assets, and clean slice metadata."""
    print("\n" + "=" * 60)
    print("Finalizing output directory")
    print("=" * 60)

    expected_names = [os.path.basename(p) for p in expected_shards]
    missing = [name for name in expected_names if not (dst_dir / name).exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing {len(missing)} converted shards in {dst_dir}: {missing[:5]}"
        )

    weight_map: dict[str, str] = {}
    total_size = 0
    for name in tqdm(expected_names, desc="Indexing shards"):
        header, shard_bytes = read_safetensors_header(dst_dir / name)
        total_size += shard_bytes
        for key in header:
            if key == "__metadata__":
                continue
            weight_map[key] = name

    copy_model_assets(src_dir, dst_dir)

    src_index_path = src_dir / "model.safetensors.index.json"
    if src_index_path.exists():
        with open(src_index_path, "r", encoding="utf-8") as f:
            model_index = json.load(f)
    else:
        model_index = {"metadata": {}, "weight_map": {}}

    model_index["metadata"] = {"total_size": total_size}
    model_index["weight_map"] = {k: weight_map[k] for k in sorted(weight_map)}

    dst_index_path = dst_dir / "model.safetensors.index.json"
    with open(dst_index_path, "w", encoding="utf-8") as f:
        json.dump(model_index, f, indent=2, ensure_ascii=False)

    with open(src_dir / "config.json", "r", encoding="utf-8") as f:
        config = json.load(f)
    config = build_output_config(config)
    with open(dst_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False, sort_keys=True)

    for slice_file in dst_dir.glob(".slice_*.json"):
        slice_file.unlink()

    print(f"Finalized shards: {len(expected_names)}")
    print(f"Total weight_map entries: {len(weight_map)}")
    print(f"Total tensor size: {total_size} bytes ({total_size / (1024**3):.2f} GiB)")
    print(f"Updated model index: {dst_index_path}")
    print(f"Updated config: {dst_dir / 'config.json'}")
    print("Done.")


# ============================================================
# Main
# ============================================================

def main(args) -> None:
    if args.skip_finalize and args.finalize_only:
        raise ValueError("--skip-finalize and --finalize-only are mutually exclusive")

    src_dir = Path(args.input_path)
    if not src_dir.exists():
        raise FileNotFoundError(f"Input path does not exist: {src_dir}")

    config_path = src_dir / "config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"Can not find config.json under {src_dir}")

    safetensor_files = sorted(glob(str(src_dir / "*.safetensors")))
    if not safetensor_files:
        raise FileNotFoundError(f"Can not find any *.safetensors under {src_dir}")

    total_shards = len(safetensor_files)
    shard_start = args.shard_start
    shard_end = total_shards if args.shard_end is None else args.shard_end
    if not (0 <= shard_start <= shard_end <= total_shards):
        raise ValueError(
            f"Invalid shard range [{shard_start}, {shard_end}) for {total_shards} shards"
        )

    if not args.dry_run and not args.output_path:
        raise ValueError("--output-path is required unless --dry-run is set")

    if args.finalize_only:
        dst_dir = Path(args.output_path)
        if not dst_dir.exists():
            raise FileNotFoundError(f"Output path does not exist: {dst_dir}")
        finalize_output(src_dir, dst_dir, safetensor_files)
        return

    selected_files = safetensor_files[shard_start:shard_end]
    if not selected_files:
        raise ValueError(f"Empty shard slice [{shard_start}, {shard_end})")

    if args.dry_run:
        print("=" * 60)
        print("Dry run: analyzing weights")
        print(f"Input path: {src_dir}")
        print(f"Shards selected: [{shard_start}, {shard_end}) / {total_shards}")
        print("=" * 60)
        dry_stats: dict[str, int] = {}
        for sf in tqdm(selected_files):
            with safe_open(sf, framework="pt", device="cpu") as f:
                for key in f.keys():
                    if is_expert_packed(key):
                        dry_stats["mxfp4_expert_packed"] = (
                            dry_stats.get("mxfp4_expert_packed", 0) + 1
                        )
                    elif is_expert_scale(key):
                        dry_stats["mxfp4_expert_scale"] = (
                            dry_stats.get("mxfp4_expert_scale", 0) + 1
                        )
                    else:
                        dry_stats["kept_original"] = dry_stats.get("kept_original", 0) + 1
        print(json.dumps(dry_stats, indent=2, ensure_ascii=False, sort_keys=True))
        return

    gpu_count = torch.cuda.device_count()
    if gpu_count <= 0:
        raise RuntimeError("No CUDA devices found")
    requested_workers = gpu_count if args.num_workers is None else args.num_workers
    if requested_workers <= 0 or requested_workers > gpu_count:
        raise ValueError(
            f"--num-workers must be in [1, {gpu_count}], got {requested_workers}"
        )
    world_size = min(requested_workers, len(selected_files))

    dst_dir = Path(args.output_path)
    dst_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("Phase 1: Kimi-K3.1-Pro MXFP4 -> INT4 conversion")
    print(f"Workers: {world_size} GPUs | Shards: [{shard_start}, {shard_end}) / {total_shards}")
    print("=" * 60)

    manager = Manager()
    shared_stats = manager.dict()

    mp.spawn(
        worker_process_shard,
        args=(
            world_size,
            selected_files,
            str(dst_dir),
            shared_stats,
            args.skip_existing,
        ),
        nprocs=world_size,
        join=True,
    )

    stats = merge_stats(dict(shared_stats))

    print("\nSlice conversion stats:")
    print(json.dumps(stats, indent=2, ensure_ascii=False, sort_keys=True))

    if args.skip_finalize:
        slice_meta_path = dst_dir / f".slice_{shard_start:04d}_{shard_end:04d}.json"
        tensor_count = stats.get("quantized_int4", 0) * 2 + stats.get("kept_non_expert", 0)
        with open(slice_meta_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "shard_start": shard_start,
                    "shard_end": shard_end,
                    "stats": stats,
                    "tensor_count": tensor_count,
                },
                f,
                indent=2,
                ensure_ascii=False,
            )
        print(f"Wrote slice metadata: {slice_meta_path} (--skip-finalize set)")
        return

    if shard_start != 0 or shard_end != total_shards:
        raise RuntimeError(
            "Partial shard range requires --skip-finalize (run --finalize-only afterwards)"
        )
    finalize_output(src_dir, dst_dir, safetensor_files)


if __name__ == "__main__":
    parser = ArgumentParser(
        description="Convert Kimi-K3.1-Pro MXFP4 expert weights to INT4"
    )
    parser.add_argument(
        "--input-path",
        type=str,
        required=True,
        help="Path to the MXFP4 Kimi-K3.1-Pro model directory",
    )
    parser.add_argument(
        "--output-path",
        type=str,
        default=None,
        help="Output directory for INT4 model",
    )
    parser.add_argument(
        "--shard-start",
        type=int,
        default=0,
        help="0-based inclusive shard start index",
    )
    parser.add_argument(
        "--shard-end",
        type=int,
        default=None,
        help="0-based exclusive shard end index (default: all shards)",
    )
    parser.add_argument(
        "-j",
        "--num-workers",
        type=int,
        default=None,
        help="Number of GPU worker processes (default: all visible GPUs)",
    )
    parser.add_argument(
        "--skip-finalize",
        action="store_true",
        help="Only convert assigned shards without writing config/index or copying assets",
    )
    parser.add_argument(
        "--finalize-only",
        action="store_true",
        help="Verify all shards, assemble index/config, and copy non-weight assets",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip shards already present and valid in output-path",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Analyze weights without writing files",
    )
    parsed_args = parser.parse_args()
    main(parsed_args)
