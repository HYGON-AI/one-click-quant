# SPDX-License-Identifier: Apache-2.0
"""
Hy4.1-flash BF16 -> INT4 / FP8 per-channel 混合量化脚本 (compressed-tensors)。

只需官方 Hy4.1-flash BF16 权重，自动生成分片索引、量化配置和独立 DFly 输出头。
保留融合专家布局。路由专家和 DFly logit correction 用 INT4，其余 FP8 层用 E4M3FN。
逐行分块处理，无需载入整个模型。依赖 PyTorch 和 NumPy，使用 CPU 即可运行。

从仓库根目录执行，可先加 --check-only 检查输入。
  python examples/hy4/quantize_hy41_flash_mixed_int4_fp8.py \\
      --input-dir /models/Hy4.1-flash \\
      --output-dir /models/Hy4.1-flash-Channel-INT4-w4a8
"""

import concurrent.futures
import copy
import hashlib
import json
import math
import os
import re
import shutil
import struct
import tempfile
from argparse import ArgumentDefaultsHelpFormatter, ArgumentParser
from collections import Counter
from pathlib import Path

import torch

FP8_MAX = torch.finfo(torch.float8_e4m3fn).max
INT4_DIVISORS = (7.0, 7.5, 8.0, 8.75, 9.5, 10.5, 12.0, 14.0, 16.0)
BLOCK_ELEMENTS = 2 * 1024**2

INDEX = "model.safetensors.index.json"
ATTN = ("linear_gate", "o_proj", "q_b_proj")
DRAFT_MLP = ("down_proj", "gate_proj", "up_proj")
CORRECTION = ("gate_proj", "up_proj", "down_proj", "out_proj")
DRAFT = "model.dfly_layers"
LC = DRAFT + ".logit_correction"
DRAFT_HEAD = DRAFT + ".lm_head.weight"
TENSOR_BYTES = {
    "F32": 4,
    "I32": 4,
    "I64": 8,
    "BF16": 2,
    "F8_E4M3": 1,
    "F16": 2,
    "U8": 1,
    "F64": 8,
    "I8": 1,
    "BOOL": 1,
}
AUX_FILES = (
    "LICENSE",
    "NOTICE",
    "chat_template.jinja",
    "configuration.json",
    "generation_config.json",
    "processor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
)
CHUNK = 8 * 1024**2


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def size(tensor):
    n = TENSOR_BYTES[tensor["dtype"]]
    for dim in tensor["shape"]:
        require(isinstance(dim, int) and dim > 0, "Invalid tensor shape")
        n *= dim
    return n


def read_header(path):
    """Check all safetensors byte ranges before copying or quantizing."""
    with path.open("rb") as f:
        prefix = f.read(8)
        require(len(prefix) == 8, f"Truncated header: {path}")
        (length,) = struct.unpack("<Q", prefix)
        require(0 < length <= 100_000_000, f"Invalid header: {path}")
        header = json.loads(f.read(length))
    header.pop("__metadata__", None)
    offset = 0
    for tensor in sorted(header.values(), key=lambda t: t["data_offsets"]):
        end = offset + size(tensor)
        require(tensor["data_offsets"] == [offset, end], f"Invalid offsets: {path}")
        offset = end
    require(path.stat().st_size == 8 + length + offset, f"Invalid file size: {path}")
    return 8 + length, header


def read_checkpoint(directory):
    index = load(directory / INDEX)["weight_map"]
    shards = {}
    tensors = {}
    for name in sorted(set(index.values())):
        require(re.fullmatch(r"model-\d+-of-\d+\.safetensors", name), f"Unexpected shard: {name}")
        start, header = read_header(directory / name)
        shards[name] = (start, header)
        for key, tensor in header.items():
            require(index.get(key) == name and key not in tensors, f"Invalid index entry: {key}")
            tensors[key] = (directory / name, start + tensor["data_offsets"][0], tensor)
    require(set(index) == set(tensors), f"Incomplete weight map: {directory}")
    return index, shards, tensors


def group(bits, strategy, targets):
    """Serialized compressed-tensors recipe. Only weights use per-channel scales."""
    weights = dict(
        num_bits=bits,
        type="int" if bits == 4 else "float",
        strategy="channel",
        symmetric=True,
        dynamic=False,
    )
    activation = dict(num_bits=8, type="float", strategy=strategy, symmetric=True, dynamic=True)
    if strategy == "group":
        weights["observer"] = "minmax"
        activation.update(group_size=128, observer=None)
    return {
        "weights": weights,
        "input_activations": activation,
        "output_activations": None,
        "targets": targets,
        "format": "pack-quantized" if bits == 4 else "float-quantized",
    }


def channel_config(source):
    """Build Hy4.1 Flash metadata from the original BF16 checkpoint."""
    text = source.get("text_config") or {}
    require(
        source.get("model_type") == "hy_v4_flash"
        and text.get("num_hidden_layers") == 42
        and text.get("first_k_dense_replace") == 1
        and all(
            type(text.get(k)) is int and text[k] > 0
            for k in ("n_routed_experts", "routed_expert_hidden_size", "moe_intermediate_size")
        )
        and source.get("dfly_num_hidden_layers") == 5
        and source.get("dfly_has_own_lm_head") is False
        and not source.get("quantization_config"),
        "Expected an unquantized Hy4.1-flash checkpoint with a shared DFly head",
    )
    # Keep the original group names for compatibility with compressed-tensors loaders.
    draft = group(
        8,
        "tensor",
        [
            rf"re:.*model\.dfly_layers\.\d+\.{module}\.{proj}$"
            for module, projections in (("mlp", DRAFT_MLP), ("self_attn", ATTN))
            for proj in projections
        ],
    )
    draft["dfly_private_lm_head"] = group(8, "group", [r"re:.*model\.dfly_layers\.lm_head$"])
    draft["dfly_lc_proj"] = group(
        4, "token", [rf"re:.*model\.dfly_layers\.logit_correction\.{proj}$" for proj in CORRECTION]
    )
    groups = {
        "linear_fp8": group(
            8, "group", [r"re:.*model\.layers\.\d+\.self_attn\.(?:linear_gate|o_proj|q_b_proj)$"]
        ),
        "moe_int4": group(
            4, "token", [r"re:.*model\.layers\.\d+\.mlp\.experts\.\d+\.(?:down_proj|gate_proj|up_proj)$"]
        ),
        "draft_fp8_block_dfly": draft,
    }
    config = copy.deepcopy(source)
    config["dfly_has_own_lm_head"] = True
    config["dfly_lm_head_provenance"] = {"source": "base", "algorithm": "rtn-v1", "mode": "fp8"}
    config["quantization_config"] = {
        "quant_method": "compressed-tensors",
        "format": "mixed-precision",
        "quantization_status": "compressed",
        "global_compression_ratio": None,
        "kv_cache_scheme": None,
        "config_groups": groups,
        "ignore": [
            r"re:^(?:language_model\.)?lm_head$",
            r"re:.*shared_head\.head$",
            r"re:^visual\..*",
            r"re:^vit\..*",
            r"re:.*model\.layers\.(?:0|42)\.self_attn\.(?:linear_gate|o_proj|q_b_proj)$",
            r"re:.*model\.layers\.42\.mlp\.experts\.\d+\.(?:down_proj|gate_proj|up_proj)$",
            r"re:.*model\.dfly_layers\.\d+\.self_attn\.kv_a_proj_with_mqa$",
            r"re:.*model\.dfly_layers\.\d+\.self_attn\.kv_b_proj$",
            r"re:.*model\.dfly_layers\.\d+\.self_attn\.q_a_proj$",
            r"re:.*model\.dfly_layers\.confidence_head\.proj$",
            r"re:.*model\.dfly_layers\.mtp_fusion\.eh_proj$",
        ],
    }
    return config


def quantization_targets():
    """Enumerate exact BF16 keys. Layer 0 and shared experts remain untouched."""
    for i in range(1, 42):
        layer = f"model.layers.{i}"
        for proj in ("gate_up_proj", "down_proj"):
            yield f"{layer}.mlp.experts.{proj}", 4
        for proj in ATTN:
            yield f"{layer}.self_attn.{proj}.weight", 8
    for i in range(5):
        for proj in ATTN:
            yield f"{DRAFT}.{i}.self_attn.{proj}.weight", 8
        for proj in DRAFT_MLP:
            yield f"{DRAFT}.{i}.mlp.{proj}.weight", 8
    for proj in CORRECTION:
        yield f"{LC}.{proj}.weight", 4
    yield DRAFT_HEAD, 8


def plan_checkpoint(shards, sources, text_config):
    """Preserve BF16 shard ownership and add the private head to the draft shard."""
    layouts = {name: dict(header) for name, (_, header) in shards.items()}
    tasks = {name: {} for name in shards}
    shapes = {name: {} for name in shards}
    experts = text_config["n_routed_experts"]
    hidden = text_config["routed_expert_hidden_size"]
    intermediate = text_config["moe_intermediate_size"]
    for base, bits in quantization_targets():
        private = base == DRAFT_HEAD
        key = "lm_head.weight" if private else base
        require(key in sources, f"Missing BF16 weight: {key}")
        path, offset, tensor = sources[key]
        shape = tensor["shape"]
        expert = ".mlp.experts." in base
        require(
            tensor["dtype"] == "BF16" and len(shape) == (3 if expert else 2), f"Invalid source: {key}"
        )
        if expert:
            expected = (
                [experts, 2 * intermediate, hidden]
                if base.endswith("gate_up_proj")
                else [experts, hidden, intermediate]
            )
            require(shape == expected, f"Incompatible fused expert shape: {key}")
        cols = shape[-1]
        require(0 < cols <= 32 * 1024**2 and cols % 8 == 0, f"Invalid row width: {key}")
        shard = sources[f"{LC}.out_proj.weight"][0].name if private else path.name
        layout = layouts[shard]
        if bits == 4:
            del layout[key]
        name = base + "_packed" if bits == 4 else base
        scale = base + "_scale"
        for dest in (name, scale):
            require(dest == key or dest not in sources, f"Conflicting output tensor: {dest}")
        layout[name] = {
            "dtype": "I32" if bits == 4 else "F8_E4M3",
            "shape": shape[:-1] + [cols // 8] if bits == 4 else shape,
        }
        layout[scale] = {"dtype": "BF16" if bits == 4 else "F32", "shape": shape[:-1] + [1]}
        tasks[shard][name] = (scale, bits, path, offset, math.prod(shape[:-1]), cols)
        if base.startswith(LC + "."):
            shape_key = base + "_shape"
            require(shape_key not in sources, f"Conflicting output tensor: {shape_key}")
            layout[shape_key] = {"dtype": "I64", "shape": [2]}
            shapes[shard][shape_key] = struct.pack("<qq", *shape)
    index = {key: shard for shard, layout in layouts.items() for key in layout}
    require(len(index) == sum(map(len, layouts.values())), "Duplicate output tensors")
    return index, {name: (layout, tasks[name], shapes[name]) for name, layout in layouts.items()}


def encode_header(layout):
    # Sort by element width so even the smallest tensor is naturally aligned.
    dst = {}
    pos = 0
    for name in sorted(layout, key=lambda k: (-TENSOR_BYTES[layout[k]["dtype"]], k)):
        t = layout[name]
        end = pos + size(t)
        dst[name] = {"dtype": t["dtype"], "shape": t["shape"], "data_offsets": [pos, end]}
        pos = end
    payload = dict(dst, __metadata__={"format": "pt"})
    raw = json.dumps(payload, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 8)
    return struct.pack("<Q", len(raw)) + raw, dst


def reference_int4_loss(x: torch.Tensor, scale: torch.Tensor):
    """Match the original eight-lane FP32 reduction when candidate errors nearly tie."""
    codes = (x * scale.reciprocal()).round_().clamp_(-8, 7)
    residuals = (x - codes * scale).reshape(x.shape[0], -1, 8)
    # Double precision here allows one FP32 rounding per fused multiply-add.
    squares = residuals.double().square_().transpose(0, 1).contiguous()
    lanes = torch.zeros_like(squares[0], dtype=torch.float32)
    for part in squares.unbind(0):
        lanes = (lanes + part).float()
    while lanes.shape[-1] > 1:
        lanes = lanes[:, 0::2] + lanes[:, 1::2]
    return lanes.flatten()


def quantize_int4_channel(x: torch.Tensor):
    """Select a BF16 scale per output channel and pack eight codes per INT32."""
    amax = x.abs().amax(dim=-1, keepdim=True)
    divisors = x.new_tensor(INT4_DIVISORS)
    scales = (amax / divisors).bfloat16().float()
    scales.masked_fill_(amax == 0, 1.0)
    # Evaluate one candidate at a time to bound temporary memory use.
    errors = torch.empty_like(scales)
    for i, scale in enumerate(scales.split(1, dim=-1)):
        codes = (x * scale.reciprocal()).round_().clamp_(-8, 7)
        errors[:, i] = codes.mul_(scale).sub_(x).square_().sum(dim=-1)

    # Recheck only contenders within FP32 accumulation noise. A plain sum
    # uses a different reduction order and can change the winning scale.
    minimum = errors.amin(dim=-1, keepdim=True)
    tolerance = torch.finfo(torch.float32).eps * (x.shape[-1] // 8 + 8) * 2
    near = (errors <= minimum * (1 + tolerance)) & (minimum > 0)
    rows, candidates = (near & (near.sum(dim=-1, keepdim=True) > 1)).nonzero(as_tuple=True)
    if rows.numel():
        errors[rows, candidates] = reference_int4_loss(x[rows], scales[rows, candidates, None])

    # min selects the first candidate on exact ties, starting with absmax/7.
    best_loss, best = errors.min(dim=-1, keepdim=True)
    best_scale = scales.gather(1, best)
    codes = (x * best_scale.reciprocal()).round_().clamp_(-8, 7).add_(8).to(torch.int32)
    shifts = torch.arange(0, 32, 4, dtype=torch.int32)
    packed = (codes.unflatten(-1, (-1, 8)) << shifts).sum(dim=-1, dtype=torch.int32)
    return packed, best_scale.bfloat16(), best_loss, errors[:, 0]


def quantize_fp8_channel(x: torch.Tensor):
    """Quantize to E4M3FN with one FP32 scale per output channel."""
    scale = x.abs().amax(dim=-1, keepdim=True) / FP8_MAX
    scale.masked_fill_(scale == 0, 1.0)
    codes = (x / scale).clamp_(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    loss = codes.float().mul_(scale).sub_(x).square_().sum(dim=-1)
    return codes, scale, loss, loss


def tensor_bytes(tensor):
    # NumPy has no native BF16 or FP8 dtype. Export the contiguous storage as bytes.
    return tensor.contiguous().view(torch.uint8).numpy().tobytes()


def quantize(raw, rows, cols, bits):
    require(
        bits in (4, 8) and rows > 0 and cols > 0 and cols % 8 == 0 and len(raw) == rows * cols * 2,
        "Invalid BF16 buffer",
    )
    x = torch.frombuffer(raw, dtype=torch.bfloat16).reshape(rows, cols).float()
    require(torch.isfinite(x).all().item(), "Non-finite BF16 weight")
    convert = quantize_int4_channel if bits == 4 else quantize_fp8_channel
    codes, scales, loss, baseline = convert(x)
    require((scales > 0).all().item(), "Invalid channel scale")
    stats = [t.sum(dtype=torch.float64).item() for t in (x.square(), loss, baseline)]
    require(all(math.isfinite(v) for v in stats), "Non-finite quantization statistics")
    require(stats[1] <= stats[2] * 1.000001 + 1e-10, "Error exceeds the absmax baseline")
    return tensor_bytes(codes), tensor_bytes(scales), stats


def convert_shard(src, target, start, header, layout, tasks, shapes):
    """Stream bounded chunks into disjoint weight and scale regions of one shard."""
    if not tasks:
        shutil.copyfile(src, target)
        require(sha256(src) == sha256(target), f"Copy mismatch: {src}")
        return {}, {}
    meta, dst = encode_header(layout)
    stats = {}
    provenance = {}
    with target.open("xb") as out, src.open("rb") as source:
        out.write(meta)

        def seek(name, offset=0):
            out.seek(len(meta) + dst[name]["data_offsets"][0] + offset)

        for name, tensor in header.items():
            if name not in layout or name in tasks:
                continue
            source.seek(start + tensor["data_offsets"][0])
            seek(name)
            remaining = size(tensor)
            while remaining:
                data = source.read(min(CHUNK, remaining))
                require(data, f"Short read: {name}")
                out.write(data)
                remaining -= len(data)
        for name, value in shapes.items():
            seek(name)
            out.write(value)
        for name, (scale, bits, path, offset, rows, cols) in tasks.items():
            step = max(1, BLOCK_ELEMENTS // cols)
            hashes = (
                {k: hashlib.sha256() for k in ("base", "weight", "scale")} if name == DRAFT_HEAD else {}
            )
            sums = [0.0, 0.0, 0.0]
            with path.open("rb") as base:
                base.seek(offset)
                for pos in range(0, rows, step):
                    count = min(step, rows - pos)
                    raw = bytearray(count * cols * 2)
                    require(base.readinto(raw) == len(raw), f"Short BF16 read: {name}")
                    codes, scales, values = quantize(raw, count, cols, bits)
                    seek(name, pos * cols * bits // 8)
                    out.write(codes)
                    seek(scale, pos * (2 if bits == 4 else 4))
                    out.write(scales)
                    if hashes:
                        hashes["base"].update(raw)
                        hashes["weight"].update(codes)
                        hashes["scale"].update(scales)
                    sums = [x + y for x, y in zip(sums, values)]
            stats[name] = sums
            if hashes:
                provenance = {k + "_sha256": v.hexdigest() for k, v in hashes.items()}
        out.flush()
        os.fsync(out.fileno())
    require(read_header(target)[1] == dst, f"Output header mismatch: {target}")
    return stats, provenance


def group_name(name):
    if not name.endswith("_packed"):
        return "fp8"
    if ".experts." in name:
        return "int4_experts"
    require(".logit_correction." in name, f"Unexpected INT4 weight: {name}")
    return "int4_logit_correction"


def summarize(stats, category):
    members = [s for name, s in stats.items() if group_name(name) == category]
    power, error, baseline = (sum(values) for values in zip(*members))
    return {
        "matrices_or_stacks": len(members),
        "relative_l2": math.sqrt(error / power) if power else 0.0,
        "absmax_rtn_relative_l2": math.sqrt(baseline / power) if power else 0.0,
    }


def run(bf16, output, workers=3, check_only=False):
    require(workers > 0, "workers must be positive")
    require(output != bf16 and bf16 not in output.parents, "Output must be outside the input")
    require(not output.exists() and not output.is_symlink(), f"Output already exists: {output}")
    config = channel_config(load(bf16 / "config.json"))
    _, shards, sources = read_checkpoint(bf16)
    index, plans = plan_checkpoint(shards, sources, config["text_config"])
    counts = Counter(group_name(name) for _, tasks, _ in plans.values() for name in tasks)
    expected = {"int4_experts": 82, "int4_logit_correction": 4, "fp8": 154}
    require(counts == expected, f"Unexpected Hy4.1 quantization layout: {counts}")
    payload = sum(size(t) for layout, _, _ in plans.values() for t in layout.values())
    files = [k for k in AUX_FILES if (bf16 / k).is_file()]
    for name in ("LICENSE", "tokenizer.json", "tokenizer_config.json"):
        require(name in files, f"Missing BF16 file: {name}")
    print(f"{len(shards)} shards, {len(index)} tensors, {payload / 1024**3:.2f} GiB payload")
    print(dict(counts), flush=True)
    if check_only:
        return

    output.parent.mkdir(parents=True, exist_ok=True)
    require(shutil.disk_usage(output.parent).free >= payload + 1024**3, "Insufficient disk space")
    # Expose the final directory only after all workers and checks succeed.
    with tempfile.TemporaryDirectory(dir=str(output.parent), prefix=".hy41-") as tmp:
        stage = Path(tmp) / "checkpoint"
        stage.mkdir()
        stats = {}
        draft = {}

        def convert(name):
            return convert_shard(bf16 / name, stage / name, *shards[name], *plans[name])

        with concurrent.futures.ThreadPoolExecutor(workers) as pool:
            pending = {pool.submit(convert, name): name for name in shards}
            for i, future in enumerate(concurrent.futures.as_completed(pending), 1):
                values, hashes = future.result()
                stats.update(values)
                draft.update(hashes)
                print(f"[{i}/{len(shards)}] {pending[future]}", flush=True)

        require(len(stats) == sum(expected.values()), "Missing quantized tensors")
        provenance = config["dfly_lm_head_provenance"]
        require(
            set(draft) == {"base_sha256", "weight_sha256", "scale_sha256"}, "Missing DFly head hashes"
        )
        provenance.update(draft)
        for name in files:
            shutil.copyfile(bf16 / name, stage / name)
        save(stage / "config.json", config)
        save(stage / INDEX, {"metadata": {"total_size": payload}, "weight_map": index})
        require(read_checkpoint(stage)[0] == index, "Output index mismatch")
        shape_count = sum(len(shapes) for _, _, shapes in plans.values())
        report = {
            "shards": len(shards),
            "tensors": len(index),
            "quantized_tensors": len(stats),
            "unchanged_tensors": len(index) - 2 * len(stats) - shape_count,
            "generated_shape_tensors": shape_count,
            "quantized_groups": [
                ".linear_fp8",
                ".moe_int4",
                ".draft_fp8_block_dfly",
                ".draft_fp8_block_dfly.dfly_private_lm_head",
                ".draft_fp8_block_dfly.dfly_lc_proj",
            ],
            "payload_bytes": payload,
        }
        for category in expected:
            report[category] = summarize(stats, category)
        save(stage / "per_channel_report.json", report)
        lines = [f"{sha256(p)}  {p.name}\n" for p in sorted(stage.iterdir())]
        (stage / "SHA256SUMS").write_text("".join(lines), encoding="utf-8")
        require(not output.exists() and not output.is_symlink(), "Output appeared during conversion")
        stage.rename(output)
    print(f"Saved {output}")


def main():
    parser = ArgumentParser(description=__doc__, formatter_class=ArgumentDefaultsHelpFormatter)
    parser.add_argument(
        "--input-dir", type=Path, required=True, help="Original Hy4.1-flash BF16 directory"
    )
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory outside the input")
    parser.add_argument("--workers", type=int, default=3, help="Concurrent shards")
    parser.add_argument(
        "--check-only", action="store_true", help="Check input layout without writing files"
    )
    args = parser.parse_args()
    require(not args.output_dir.is_symlink(), "Refusing symlink output")
    if "OMP_NUM_THREADS" not in os.environ:
        torch.set_num_threads(min(4, torch.get_num_threads()))
    run(
        args.input_dir.resolve(),
        args.output_dir.resolve(),
        args.workers,
        args.check_only,
    )


if __name__ == "__main__":
    main()
