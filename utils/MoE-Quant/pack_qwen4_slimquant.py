"""Pack Qwen4 GPTQ with a shared PLE/MTP RTN plan for SlimQuant and compressed-tensors."""

from __future__ import annotations

import argparse
import json
import logging
import pickle
from collections import defaultdict
from pathlib import Path

import torch
from safetensors import safe_open

from preprocess.fused_RTN import finalize, targets, verify
from preprocess.fused_RTN.models.qwen_flash_next import (
    QWEN4_PLE_MTP_MODULES,
    QWEN38_NGRAM_MODULES,
    Qwen38FlashNextCheckpointAdapter,
    _glob_matches,
)
from preprocess.fused_RTN.rtn import chunk_rows_for, pack_int4_nibbles, pack_slimquant_rtn
from preprocess.fused_RTN.writer import ShardWriter
from src.models.qwen4_moe_adapter import Qwen4MoeAdapter


def expert_parts(module: str, num_experts: int):
    """Yield the original GPTQ directories in fused [expert, gate then up, K] order."""
    prefix, projection = module.rsplit(".", 1)
    projections = ("gate_proj", "up_proj") if projection == "gate_up_proj" else ("down_proj",)
    for expert in range(num_experts):
        for part, name in enumerate(projections):
            yield expert, part, f"{prefix}.{expert}.{name}"


def build_plan(config, weight_map, intermediate, *, ple_mtp_w8a8=False):
    metadata = torch.load(intermediate / "metadata.pt", map_location="cpu", weights_only=True)
    if (
        config["model_type"] != "qwen4_moe"
        or not metadata.get("complete")
        or metadata["bits"] != 4
        or not metadata["sym"]
        or metadata["group_size"] is not None
    ):
        raise ValueError("Expected a complete Qwen4-MoE symmetric per-channel W4A8 GPTQ run.")

    adapter = Qwen38FlashNextCheckpointAdapter(config)
    # Replay quant.py's exclusions, replacing the blanket MTP skip with its RTN rules.
    ignore = Qwen4MoeAdapter().mtp_int8_ignore(metadata["ignore"])
    plan = targets.build_quant_plan(
        targets.module_refs_from_keys(weight_map), mq_adapter=adapter,
        user_ignore=ignore, force_int8=metadata["force_int8"], default_bits=4, activation_bits=8,
    )
    compression = adapter.build_compression_config(plan, activation_bits=8, pack_format="slimquant")
    int4_modules = {module for module, bits in plan.bits.items() if bits == 4}
    if set(plan.bits.values()) != {4, 8} or int4_modules != plan.bare_modules:
        raise ValueError("Expected fused INT4 experts and INT8 dense projections.")

    expected = set()
    num_experts = config["text_config"]["num_experts"]
    for module, bits in plan.bits.items():
        if module.startswith("mtp."):
            continue
        if bits == 4:
            expected.update(name for _, _, name in expert_parts(module, num_experts))
        else:
            expected.add(module)
    actual = {
        path.name for path in intermediate.iterdir()
        if (path / "quantized_weight.pt").is_file()
    }
    if expected != actual:
        raise ValueError(
            "GPTQ quantized_weight.pt files disagree with the fused Qwen4 plan. "
            f"Missing: {sorted(expected - actual)[:5]}, unexpected: {sorted(actual - expected)[:5]}"
        )
    logging.info("Found all %d expected GPTQ projection files", len(expected))
    if ple_mtp_w8a8:
        enable_ple_mtp_w8a8(adapter, weight_map, plan, compression)
    else:
        compression["mixed_precision"].pop("ngram_embedding")
    validate_slimquant_plan(adapter, weight_map, plan, compression)
    return adapter, plan, compression


def validate_slimquant_plan(adapter, weight_map, plan, compression):
    """Check effective bit widths after applying ignores to each concrete module."""
    groups = compression["mixed_precision"].values()
    modules = {key.removesuffix(".weight") for key in weight_map}
    for module in sorted(modules | plan.bits.keys()):
        widths = {
            group["weight_bits"] for group in groups
            if any(_glob_matches(pattern, module) for pattern in group["modules"])
        }
        if adapter.match_ignore(module, compression["ignore"]):
            widths.clear()
        bits = plan.bits.get(module)
        expected = {bits} if bits is not None else set()
        if module not in modules or widths != expected:
            raise ValueError(
                f"SlimQuant config disagrees with the plan for {module}: "
                f"declared bits {sorted(widths)}, planned bits {bits}"
            )


def enable_ple_mtp_w8a8(adapter, weight_map, plan, compression):
    """Keep the main GPTQ plan and add BF16 RTN targets to the same checkpoint."""
    if any(k.endswith(".weight_scale") for k in weight_map):
        raise ValueError("Use the original BF16 model as the source for --ple-mtp-w8a8")
    shared = {adapter.embedding_weight_key(), "lm_head.weight"}
    if not shared <= weight_map.keys():
        raise ValueError(f"Missing weights shared with MTP: {sorted(shared - weight_map.keys())}")

    # Only main experts use packed nibbles. The two MTP expert tensors keep
    # their bare names, full input width and unscaled FP32 row scales.
    mixed = compression["mixed_precision"]
    experts = mixed["experts"]["modules"]
    mixed["experts"]["modules"] = [p for p in experts if not p.startswith("mtp.")]
    mtp_experts = [p for p in experts if p.startswith("mtp.")]
    extra = list(QWEN4_PLE_MTP_MODULES) + mtp_experts
    mixed["w8a8_include"]["modules"].extend(extra)

    modules = {k.removesuffix(".weight"): k for k in weight_map}
    previous = set(plan.bits)
    parts = int(adapter.text_config["split_ngram_parts"])
    for pattern in extra + list(QWEN38_NGRAM_MODULES):
        hits = {m for m in modules if _glob_matches(pattern, m)}
        if not hits:
            raise ValueError(f"Missing BF16 RTN target: {pattern}")
        if pattern in mtp_experts and not hits <= plan.bare_modules:
            raise ValueError(f"Expected fused MTP expert tensors for {pattern}")
        if pattern in QWEN38_NGRAM_MODULES:
            prefixes = {m.rsplit("_", 1)[0] for m in hits}
            if hits != {f"{prefix}_{i}" for prefix in prefixes for i in range(parts)}:
                raise ValueError(f"Expected {parts} contiguous ngram shards per PLE layer")
        for module in hits:
            plan.bits[module] = 8
            plan.weight_key[module] = modules[module]

    # A single regex may exclude both a new RTN target and unrelated BF16
    # modules. Narrow only affected rules to their remaining concrete matches.
    added = plan.bits.keys() - previous
    keep, excluded = [], set()
    for rule in plan.ignore:
        if any(adapter.match_ignore(m, [rule]) for m in added):
            excluded.update(m for m in modules.keys() - added if adapter.match_ignore(m, [rule]))
        else:
            keep.append(rule)
    plan.ignore = keep + sorted(m for m in excluded if not adapter.match_ignore(m, keep))
    compression["ignore"] = plan.ignore


def load_projection(intermediate, module, bits, shape):
    """Validate a single GPTQ payload for both verification and real packing."""
    path = intermediate / module / "quantized_weight.pt"
    try:
        data = torch.load(path, map_location="cpu", weights_only=True)
    except (EOFError, OSError, RuntimeError, pickle.UnpicklingError) as exc:
        raise ValueError(f"Cannot read GPTQ projection {path}") from exc
    if not isinstance(data, dict) or not all(
        torch.is_tensor(data.get(k)) for k in ("qweight", "scale", "zero")
    ):
        raise ValueError(f"{path}: expected qweight, scale and zero tensors")
    codes, scale, zero = data["qweight"], data["scale"], data["zero"]
    if data.get("bits") != bits or codes.dtype != torch.uint8 or tuple(codes.shape) != tuple(shape):
        raise ValueError(f"{path}: expected {bits}-bit GPTQ codes with shape {shape}")
    if scale.shape != (shape[0], 1) or zero.shape != scale.shape:
        raise ValueError(f"{path}: expected one scale and zero point per output channel")
    if not torch.isfinite(scale).all() or not (scale > 0).all() or not (zero == 2**(bits - 1)).all():
        raise ValueError(f"{path}: invalid symmetric GPTQ scale or zero point")
    if bits == 4 and codes.max() > 15:
        raise ValueError(f"{path}: code exceeds INT4 range")
    return codes, scale, zero


def pack_projection(intermediate, module, bits, shape):
    codes, scale, zero = load_projection(intermediate, module, bits, shape)
    scale = scale.float()
    # Re-encode the saved GPTQ codes directly. Subtract before narrowing (INT8 zero is 128).
    signed = (codes.to(torch.int16) - zero.to(torch.int16)).to(torch.int8)
    if bits == 4:
        return pack_int4_nibbles(signed), scale / 16.0
    return signed, scale


def expert_projection_shape(module, shape):
    _, rows, cols = shape
    parts = 2 if module.endswith(".gate_up_proj") else 1
    if rows % parts or cols % 2:
        raise ValueError(f"Invalid fused expert shape for {module}: {shape}")
    return rows // parts, cols


def pack_experts(intermediate, module, shape):
    experts, rows, cols = shape
    height, _ = expert_projection_shape(module, shape)
    weight = torch.empty((experts, rows, cols // 2), dtype=torch.int8)
    scale = torch.empty((experts, rows, 1), dtype=torch.float32)
    for expert, part, name in expert_parts(module, experts):
        section = slice(part * height, (part + 1) * height)
        weight[expert, section], scale[expert, section] = pack_projection(
            intermediate, name, 4, (height, cols)
        )
    return weight, scale


def compressed_tensors_layout(plan, num_experts):
    """Expand fused names for CT. Only main GPTQ experts have packed INT4 weights."""
    from pack_quantized_model import prepare_quantization_config

    bits = {}
    for module, width in plan.bits.items():
        if module in plan.bare_modules:
            for _, _, name in expert_parts(module, num_experts):
                bits[name] = width
        else:
            bits[module] = width
    # The resolved plan already includes the RTN targets and their exclusions.
    args = argparse.Namespace(
        activation_bits=8, group_size=None, ignore=plan.ignore, quantize_only_experts=False,
    )
    config = prepare_quantization_config(args, Qwen4MoeAdapter(), bits)
    int4 = config["config_groups"]["group_int4"]
    # The generic layer regex also matches mtp.layers.0. Keep MTP in the
    # fallback INT8 Linear group even where decoder layer numbers overlap.
    int4["targets"] = [
        r"re:^(?!mtp\.)" + target.removeprefix("re:") for target in int4["targets"]
    ]
    for name, width in bits.items():
        if Qwen4MoeAdapter.match_ignore(name, config["ignore"]) or (
            Qwen4MoeAdapter.match_ignore(name, int4["targets"]) != (width == 4)
        ):
            raise ValueError(f"CT config disagrees with the INT{width} plan for {name}")
    return config, bits


def write_ct_experts(writer, intermediate, module, shape, *, rtn=None):
    """Write separate gate/up/down projections, without requantizing any codes."""
    from pack_quantized_model import pack_weight

    height, cols = expert_projection_shape(module, shape)
    for expert, part, name in expert_parts(module, shape[0]):
        if rtn is None:
            codes, scale, zero = load_projection(intermediate, name, 4, (height, cols))
            packed = pack_weight({"qweight": codes, "scale": scale, "zero": zero}, 4, True)
        else:
            rows = slice(part * height, (part + 1) * height)
            packed = {k: tensor[expert, rows] for k, tensor in rtn.items()}
        writer.add({f"{name}.{k}": tensor for k, tensor in packed.items()})


@torch.inference_mode()
def pack_checkpoint(
    source, intermediate, output, shard_mb, *, ple_mtp_w8a8=False, dry_run=False, verify_gptq=False,
    pack_format="slimquant",
):
    ct = pack_format == "compressed-tensors"
    if ct and not ple_mtp_w8a8:
        raise ValueError("Use --ple-mtp-w8a8 with compressed-tensors or the legacy --mtp-int4 packer.")
    dry_run = dry_run or verify_gptq
    if shard_mb <= 0:
        raise ValueError("--max-shard-size-mb must be positive")
    if not dry_run and output.exists() and any(output.iterdir()):
        raise ValueError(f"Packed output directory is not empty: {output}")
    config = json.loads((source / "config.json").read_text())
    weight_map = json.loads((source / "model.safetensors.index.json").read_text())["weight_map"]
    adapter, plan, compression = build_plan(
        config, weight_map, intermediate, ple_mtp_w8a8=ple_mtp_w8a8,
    )
    if ct:
        compression, ct_bits = compressed_tensors_layout(plan, adapter.text_config["num_experts"])
    logging.info("%s: %s, weight bits/counts %s", output, compression["quant_method"], plan.counts())
    writer = None if dry_run else ShardWriter(output, max_shard_bytes=shard_mb * 1024**2)
    by_shard = defaultdict(list)
    for key, filename in weight_map.items():
        by_shard[filename].append(key)

    for filename, keys in sorted(by_shard.items()):
        with safe_open(source / filename, framework="pt", device="cpu") as shard:
            for key in keys:
                view = shard.get_slice(key)
                module = key.removesuffix(".weight")
                bits = plan.bits.get(module)
                if bits is None:
                    if not dry_run:
                        writer.add({key: shard.get_tensor(key)})
                    continue
                shape = view.get_shape()
                if ple_mtp_w8a8 and view.get_dtype() != "BF16":
                    raise ValueError(f"Expected original BF16 weight for {key}")
                if module in plan.bare_modules and (
                    len(shape) != 3 or shape[0] != adapter.text_config["num_experts"]
                ):
                    raise ValueError(f"Unexpected fused expert count or rank for {key}: {shape}")
                use_rtn = module.startswith("mtp.") or ".ple." in module
                if dry_run:
                    if not use_rtn and bits == 4:
                        proj_shape = expert_projection_shape(module, shape)
                        if verify_gptq:
                            for _, _, name in expert_parts(module, shape[0]):
                                load_projection(intermediate, name, bits, proj_shape)
                    elif not use_rtn and verify_gptq:
                        load_projection(intermediate, module, bits, shape)
                    continue
                if ct and bits == 4:
                    write_ct_experts(writer, intermediate, module, shape)
                    continue
                if use_rtn:
                    # Match --mtp-int4: round the INT4 scale to BF16, keep INT8 scales in FP32.
                    packed = pack_slimquant_rtn(
                        shard.get_tensor(key), bits, round_scale_bf16=(bits == 4),
                        chunk_rows=chunk_rows_for(shape[-1]),
                    )
                    weight, scale = packed["weight"], packed["weight_scale"]
                    if not torch.isfinite(scale).all() or not (scale > 0).all():
                        raise ValueError(f"Invalid RTN scales for {key}")
                elif bits == 4:
                    weight, scale = pack_experts(intermediate, module, shape)
                else:
                    weight, scale = pack_projection(intermediate, module, bits, shape)
                width = shape[-1] // 2 if bits == 4 else shape[-1]
                if weight.shape != (*shape[:-1], width) or scale.shape != (*shape[:-1], 1):
                    raise ValueError(f"Unexpected packed INT{bits} weight or scale shape for {key}")
                if ct and module in plan.bare_modules:
                    write_ct_experts(writer, intermediate, module, shape, rtn=packed)
                else:
                    writer.add({key: weight, plan.scale_key(module): scale})

    if dry_run:
        if verify_gptq:
            logging.info("Validated all GPTQ projection payloads. No weights written.")
        else:
            logging.info("Plan check complete. GPTQ payloads were not read. No weights written.")
        return
    finalize.dump_rank_weight_map(writer)
    packed_map = finalize.merge_ranks(output, world_size=1)
    expected = set(weight_map)
    verify_weights = plan.weight_key
    if ct:
        expected.difference_update(plan.bare_modules)
        verify_weights = {}
        for name, bits in ct_bits.items():
            if bits == 4:
                expected.update({f"{name}.weight_packed", f"{name}.weight_shape"})
            else:
                verify_weights[name] = f"{name}.weight"
                expected.add(f"{name}.weight")
            expected.add(f"{name}.weight_scale")
    else:
        expected.update(plan.scale_key(m) for m in plan.bits)
    if packed_map.keys() != expected:
        raise ValueError(f"Packed keys do not match the plan for {output}")
    finalize.write_index(output, packed_map)
    adapter.copy_artifacts(str(source), str(output))
    finalize.write_config(
        model_dir=str(source), save_dir=output, quantization_config=compression,
        section="quantization_config" if ct else adapter.quant_config_section,
        normalize_config_fields=False, config_hook=adapter.adjust_config if ple_mtp_w8a8 else None,
    )
    verify.verify_packed(
        output, source_keys=expected, quantized_modules=set(verify_weights),
        quantized_weight_keys=verify_weights, require_quant_method=compression["quant_method"],
    )
    logging.info("%s packed successfully: %s", compression["quant_method"], output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_name_or_path", type=Path, required=True)
    parser.add_argument("--quantized_model_path", type=Path, required=True)
    parser.add_argument("--packed_model_path", type=Path, required=True)
    parser.add_argument("--max-shard-size-mb", type=int, default=4096)
    parser.add_argument("--pack-format", choices=("slimquant", "compressed-tensors"), default="slimquant")
    parser.add_argument("--ple-mtp-w8a8", action="store_true",
                        help="Pack INT8 PLE and MTP with the main GPTQ weights in one checkpoint")
    parser.add_argument("--dry-run", action="store_true",
                        help="Check metadata, file coverage and source headers without reading GPTQ payloads")
    parser.add_argument("--verify-gptq", action="store_true",
                        help="Also validate every GPTQ projection on CPU. Implies --dry-run")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    pack_checkpoint(
        args.model_name_or_path, args.quantized_model_path,
        args.packed_model_path, args.max_shard_size_mb,
        ple_mtp_w8a8=args.ple_mtp_w8a8, dry_run=args.dry_run, verify_gptq=args.verify_gptq,
        pack_format=args.pack_format,
    )
