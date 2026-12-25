#!/usr/bin/env python3
"""Export GLM-5.3 BF16 with MXFP4 experts and NVFP4-matched layer formats."""

import argparse
import json
import os
import re
import shutil
import tempfile
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from quantize_glm5_3_fp8_to_mxfp4 import RULES, ShardReader, quantize_mxfp4, rebuild_index


CONFIG = "config.json"
INDEX = "model.safetensors.index.json"
EXPERT_WEIGHT = re.compile(
    r"(model\.layers\.\d+\.mlp\.experts)\.\d+\.(?:gate|up|down)_proj\.weight$"
)


def checkpoint_index(path):
    return json.loads((path / INDEX).read_text())["weight_map"]


def inspect_checkpoint(root, weight_map):
    names_by_shard = defaultdict(set)
    for name, shard in weight_map.items():
        names_by_shard[shard].add(name)
    tensors = {}
    for shard, expected in sorted(names_by_shard.items()):
        with safe_open(str(root / shard), framework="pt", device="cpu") as handle:
            if set(handle.keys()) != expected:
                raise ValueError(f"{root / shard}: tensors differ from the index")
            for name in expected:
                tensor = handle.get_slice(name)
                tensors[name] = (tensor.get_dtype(), tuple(tensor.get_shape()))
    return names_by_shard, tensors


def conversion_plan(source, reference):
    source_map = checkpoint_index(source)
    reference_map = checkpoint_index(reference)
    reference_config = json.loads((reference / CONFIG).read_text())["quantization_config"]
    groups = reference_config["config_groups"].values()
    mx_targets = set()
    fp8_targets = set()
    for group in groups:
        bits = group["weights"]["num_bits"]
        if bits == 4 and group["weights"]["group_size"] == 16:
            mx_targets.update(group["targets"])
        elif bits == 8 and not group["input_activations"]["dynamic"]:
            fp8_targets.update(group["targets"])
        else:
            raise ValueError(f"Unexpected reference quantization scheme: {group['weights']}")

    source_shards, source_tensors = inspect_checkpoint(source, source_map)
    _, reference_tensors = inspect_checkpoint(reference, reference_map)
    weight_names = {
        key for key in reference_tensors
        if key.rsplit(".", 1)[-1] not in {"weight_scale", "weight_scale_2", "input_scale"}
    }
    if source_tensors.keys() != weight_names:
        difference = source_tensors.keys() ^ weight_names
        raise ValueError(f"Source and reference tensor names differ: {sorted(difference)[:8]}")

    mx_weights, static_input_scales = set(), {}
    with ExitStack() as stack:
        reader = ShardReader(str(reference), stack)
        for key, (source_dtype, shape) in source_tensors.items():
            target_dtype, target_shape = reference_tensors[key]
            expert = EXPERT_WEIGHT.fullmatch(key)
            module = key.removesuffix(".weight")
            if expert and expert[1] in mx_targets:
                rows, cols = shape
                if (source_dtype != "BF16" or cols % 32
                        or (target_dtype, target_shape) != ("U8", (rows, cols // 2))):
                    raise ValueError(f"{key}: incompatible expert shapes or dtypes")
                mx_weights.add(key)
            elif key.endswith(".weight") and module in fp8_targets:
                if (source_dtype, target_dtype, shape) != ("BF16", "F8_E4M3", target_shape):
                    raise ValueError(f"{key}: incompatible static FP8 projection")
                scale_key = module + ".input_scale"
                scale = reader.get(reference_map[scale_key], scale_key)
                if scale.dtype != torch.float32 or scale.numel() != 1:
                    raise ValueError(f"{scale_key}: expected one FP32 activation scale")
                value = scale.item()
                if not (0 < value < float("inf")):
                    raise ValueError(f"{scale_key}: invalid activation scale {value}")
                static_input_scales[key] = value
            elif (source_dtype, shape) != (target_dtype, target_shape):
                raise ValueError(f"{key}: BF16 source differs from reference storage format")

    if len(mx_weights) != len(mx_targets) * 256 * 3 or len(static_input_scales) != 9:
        raise ValueError("Expected 256 experts per targeted layer and nine static FP8 projections")
    return source_shards, mx_weights, static_input_scales, mx_targets


def convert_shards(rank, devices, source, dest, shards, mx_weights, input_scales, rule):
    device = devices[rank]
    if device.type == "cuda":
        torch.cuda.set_device(device)
    for index in range(rank, len(shards), len(devices)):
        shard = shards[index]
        print(f"[{index + 1}/{len(shards)}] {device} {shard}", flush=True)
        with safe_open(str(source / shard), framework="pt", device="cpu") as handle:
            output = {}
            for key in handle.keys():
                weight = handle.get_tensor(key)
                if key in mx_weights:
                    module = key.removesuffix(".weight")
                    packed, scale = quantize_mxfp4(weight.to(device), rule)
                    output[module + ".weight_packed"] = packed.cpu()
                    output[module + ".weight_scale"] = scale.cpu()
                    continue
                if key in input_scales:
                    module = key.removesuffix(".weight")
                    values = weight.to(device=device, dtype=torch.float32)
                    bound = torch.finfo(torch.float8_e4m3fn).max
                    scale = (values.abs().amax() / bound).clamp_min(torch.finfo(torch.float32).tiny)
                    weight = (values / scale).clamp(-bound, bound).to(torch.float8_e4m3fn).cpu()
                    output[module + ".weight_scale"] = scale.cpu()
                    output[module + ".input_scale"] = torch.tensor(input_scales[key], dtype=torch.float32)
                output[key] = weight
            save_file(output, str(dest / shard), metadata={"format": "pt"})


def quantization_config(mx_targets, input_scales, moe_activation="mxfp4"):
    mx = {
        "num_bits": 4, "type": "float", "strategy": "group",
        "group_size": 32, "scale_dtype": "torch.uint8", "symmetric": True,
    }
    fp8 = {
        "num_bits": 8, "type": "float", "strategy": "tensor",
        "dynamic": False, "symmetric": True,
    }
    moe_input = {**mx, "dynamic": True}
    if moe_activation == "mxfp8":
        moe_input = {**moe_input, "num_bits": 8}
    layers = "|".join(str(i) for i in sorted(int(name.split(".")[2]) for name in mx_targets))
    return {
        "quant_method": "compressed-tensors",
        "quantization_status": "compressed",
        "format": "mixed-precision",
        "config_groups": {
            "group_mxfp4": {
                "format": "mxfp4-pack-quantized",
                "targets": [rf"re:.*\.layers\.(?:{layers})\.mlp\.experts\.\d+\.(?:gate|up|down)_proj$"],
                "weights": {**mx, "dynamic": False},
                "input_activations": moe_input,
            },
            "group_fp8_static": {
                "format": "float-quantized",
                "targets": sorted(key.removesuffix(".weight") for key in input_scales),
                "weights": fp8,
                "input_activations": fp8,
            },
        },
    }


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--input-dir", type=Path, default=Path("/ssd/model/GLM-5.3-BF16"),
                        help="Source BF16 model")
    parser.add_argument("--reference-dir", type=Path, default=Path("/ssd/model/GLM-5.3-NVFP4"),
                        help="Reference layer formats and static FP8 activation scales")
    parser.add_argument("--output-dir", type=Path, default=Path("/ssd/model/GLM-5.3-BF16-MXFP4"),
                        help="Destination checkpoint")
    parser.add_argument("--device", default="auto", help="auto uses all visible GPUs, then CPU")
    parser.add_argument("--rule", choices=sorted(RULES), default="vllm", help="MXFP4 rounding rule")
    parser.add_argument("--moe-activation", choices=("mxfp4", "mxfp8"), default="mxfp4",
                        help="Dynamic routed expert activation format")
    parser.add_argument("--dry-run", action="store_true", help="Validate source and reference headers")
    args = parser.parse_args()
    source, reference, dest = (p.resolve() for p in (args.input_dir, args.reference_dir, args.output_dir))
    if any(dest == root or root in dest.parents for root in (source, reference)):
        parser.error("Output must be outside both input directories")

    source_shards, mx_weights, input_scales, mx_targets = conversion_plan(source, reference)
    shards = sorted(source_shards)
    print(f"{len(shards)} source shards, {len(mx_weights):,} MXFP4 projections, "
          f"{len(input_scales)} static FP8 projections", flush=True)
    if args.dry_run:
        return
    if dest.exists():
        raise FileExistsError(dest)
    if args.device == "auto":
        count = min(torch.cuda.device_count(), len(shards))
        devices = tuple(torch.device("cuda", i) for i in range(count)) or (torch.device("cpu"),)
    else:
        device = torch.device(args.device)
        devices = (torch.device("cuda", 0) if args.device == "cuda" else device,)
    print("Devices:", ", ".join(map(str, devices)), flush=True)

    config = json.loads((source / CONFIG).read_text())
    config["quantization_config"] = quantization_config(
        mx_targets, input_scales, args.moe_activation
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{dest.name}.", dir=dest.parent) as tmp:
        staged = Path(tmp) / "checkpoint"
        staged.mkdir()
        worker_args = (devices, source, staged, shards, mx_weights, input_scales, args.rule)
        if len(devices) > 1:
            torch.multiprocessing.spawn(convert_shards, args=worker_args, nprocs=len(devices))
        else:
            convert_shards(0, *worker_args)
        for path in sorted(source.iterdir()):
            if path.is_file() and not path.name.startswith(".") and path.name not in {CONFIG, INDEX} \
                    and path.suffix != ".safetensors":
                shutil.copy2(path, staged / path.name)
        rebuild_index(str(source), str(staged), shards)
        (staged / CONFIG).write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n")
        os.rename(staged, dest)
    print(f"Saved {dest}", flush=True)


if __name__ == "__main__":
    main()
