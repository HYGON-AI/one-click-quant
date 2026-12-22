"""Finalise the packed directory: merge EP shards, index, config, artifacts.

Adapted from ``preprocess/fused_MOEQuant/pack_bridge.py`` (merge / renumber /
metadata helpers) without the GPTQ-specific parts.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# rank shard bookkeeping
# ---------------------------------------------------------------------------
def dump_rank_weight_map(writer: Any) -> None:
    """Flush the writer and persist its local weight map for ``merge_ranks``."""
    writer.flush()
    path = Path(writer.out_dir) / "weight_map.json"
    path.write_text(
        json.dumps(
            {"weight_map": writer.weight_map, "layer_bits": writer.layer_bits},
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def merge_ranks(
    save_dir: str | Path, *, world_size: int, resumable: bool = False,
) -> Dict[str, str]:
    """Merge ``rank_*/shard-*.safetensors`` -> ``model-XXXXX-of-YYYYY.safetensors``.

    Rank0 only. Detects duplicate weight_map keys and raises.
    """
    root = Path(save_dir)
    if world_size <= 1 and not resumable:
        return _renumber_shards_in_dir(root)

    rank_dirs = [root / f"rank_{r}" for r in range(world_size)]
    for d in rank_dirs:
        if not d.is_dir():
            raise FileNotFoundError(f"missing EP rank dir for merge: {d}")

    per_rank_files: List[List[str]] = []
    for d in rank_dirs:
        per_rank_files.append(sorted(p.name for p in d.glob("shard-*.safetensors")))

    total = sum(len(x) for x in per_rank_files)
    if total == 0:
        raise RuntimeError(f"merge_ranks: no shard-*.safetensors under {root}/rank_*")

    weight_map: Dict[str, str] = {}
    global_i = 0
    for rank, files in enumerate(per_rank_files):
        rank_dir = rank_dirs[rank]
        local_index_path = rank_dir / "weight_map.json"
        local_map: Dict[str, str] = {}
        if local_index_path.is_file():
            local_map = json.loads(local_index_path.read_text(encoding="utf-8")).get(
                "weight_map", {}
            )
        for fname in files:
            global_i += 1
            dst_name = f"model-{global_i:05d}-of-{total:05d}.safetensors"
            src = rank_dir / fname
            dst = root / dst_name
            if resumable:
                # Interrupted merges can be repeated without copying any weights.
                if not dst.exists():
                    os.link(src, dst)
                elif not dst.samefile(src):
                    raise FileExistsError(f"unrelated merge target exists: {dst}")
            else:
                if dst.exists():
                    raise FileExistsError(f"merge target exists: {dst}")
                shutil.move(str(src), str(dst))
            keys = [k for k, v in local_map.items() if v == fname]
            if not keys:
                from safetensors import safe_open

                with safe_open(dst, framework="pt", device="cpu") as f:
                    keys = list(f.keys())
            for key in keys:
                if key in weight_map:
                    raise ValueError(
                        f"merge_ranks: duplicate key {key!r} "
                        f"(was {weight_map[key]}, also in rank_{rank}/{fname})"
                    )
                weight_map[key] = dst_name

    if not resumable:
        for d in rank_dirs:
            shutil.rmtree(d, ignore_errors=True)
    logger.info("merge_ranks: %s shards -> %s", total, root)
    return weight_map


def _renumber_shards_in_dir(root: Path) -> Dict[str, str]:
    files = sorted(p.name for p in root.glob("shard-*.safetensors"))
    local_index_path = root / "weight_map.json"
    local_map: Dict[str, str] = {}
    if local_index_path.is_file():
        local_map = json.loads(local_index_path.read_text(encoding="utf-8")).get(
            "weight_map", {}
        )
    total = len(files)
    weight_map: Dict[str, str] = {}
    for i, fname in enumerate(files, start=1):
        dst_name = f"model-{i:05d}-of-{total:05d}.safetensors"
        src = root / fname
        dst = root / dst_name
        os.replace(src, dst)
        keys = [k for k, v in local_map.items() if v == fname]
        if not keys:
            from safetensors import safe_open

            with safe_open(dst, framework="pt", device="cpu") as f:
                keys = list(f.keys())
        for key in keys:
            if key in weight_map:
                raise ValueError(f"duplicate key while renumbering: {key}")
            weight_map[key] = dst_name
    if local_index_path.is_file():
        local_index_path.unlink()
    return weight_map


def _renormalize_model_shard_names(root: Path, weight_map: Dict[str, str]) -> None:
    """Rewrite ``model-XXXXX-of-YYYYY`` so YYYYY == number of distinct shards."""
    ordered: List[str] = []
    seen: Set[str] = set()
    for fname in weight_map.values():
        if fname not in seen:
            seen.add(fname)
            ordered.append(fname)
    total = len(ordered)
    if total == 0:
        return
    tmp_map: Dict[str, str] = {}
    for i, old in enumerate(ordered):
        tmp = f".renorm-{i:05d}.safetensors.tmp"
        src = root / old
        if not src.is_file():
            raise FileNotFoundError(f"renormalize missing shard: {src}")
        os.replace(src, root / tmp)
        tmp_map[old] = tmp
    final_map: Dict[str, str] = {}
    for i, old in enumerate(ordered, start=1):
        final = f"model-{i:05d}-of-{total:05d}.safetensors"
        os.replace(root / tmp_map[old], root / final)
        final_map[old] = final
    for key, old in list(weight_map.items()):
        weight_map[key] = final_map.get(old, old)
    logger.info("renormalize_model_shard_names: %s shards", total)


# ---------------------------------------------------------------------------
# metadata
# ---------------------------------------------------------------------------
def build_quantization_config(
    plan: Any,
    *,
    activation_bits: int,
    adapter: Any = None,
    present_modules: Optional[Sequence[str]] = None,
    pack_format: str = "slimquant",
    weight_dtype: Optional[str] = None,
) -> Dict[str, Any]:
    """Pack metadata for slimquant or compressed-tensors.

    Model families that publish a richer scheme (Qwen3.8-Flash-Next needs
    ``mixed_precision`` so the runtime knows W4 from W8) hand the whole block to
    the checkpoint adapter via ``build_compression_config``.
    """
    dtype = str(
        weight_dtype
        if weight_dtype is not None
        else getattr(plan, "weight_dtype", "int8")
        or "int8"
    ).lower()
    if adapter is not None and hasattr(adapter, "build_compression_config"):
        return adapter.build_compression_config(
            plan,
            activation_bits=activation_bits,
            present_modules=present_modules,
            pack_format=pack_format,
            weight_dtype=dtype,
        )
    if str(pack_format) == "compressed-tensors":
        return build_compressed_tensors_w8a8_config(
            plan, activation_bits=activation_bits, weight_dtype=dtype
        )
    if int(activation_bits) != 8:
        raise ValueError(
            "slimquant_w4a8 requires --activation-bits 8 (dynamic per-token INT8)"
        )
    return {
        "activation_scheme": "dynamic",
        "quant_method": "slimquant_w4a8",
        "ignore": list(plan.ignore),
        "modules_to_not_convert": list(plan.ignore),
    }


def build_compressed_tensors_w8a8_config(
    plan: Any,
    *,
    activation_bits: int = 8,
    weight_dtype: str = "int8",
) -> Dict[str, Any]:
    """compressed-tensors W8A8 block (channel weights + token acts).

    ``weight_dtype=int8`` -> ``format=int-quantized`` / ``type=int`` (default).
    ``weight_dtype=fp8``  -> ``format=float-quantized`` / ``type=float``
    (aligns with ``templates/slimquant/config.py`` fp8 branch). Requires an
    all-8-bit ``plan``.
    """
    if int(activation_bits) != 8:
        raise ValueError(
            "compressed-tensors W8A8 requires --activation-bits 8, got "
            f"{activation_bits}"
        )
    dtype = str(weight_dtype or "int8").lower()
    if dtype not in ("int8", "fp8"):
        raise ValueError(f"unsupported weight_dtype={weight_dtype!r}; use int8|fp8")
    bad = [(m, int(b)) for m, b in plan.bits.items() if int(b) != 8]
    if bad:
        preview = ", ".join(f"{m}={b}" for m, b in bad[:5])
        raise ValueError(
            "compressed-tensors pack-format requires an all-8-bit plan; "
            f"non-8-bit modules: {preview}"
            + (f" (+{len(bad) - 5} more)" if len(bad) > 5 else "")
        )
    is_fp8 = dtype == "fp8"
    qtype = "float" if is_fp8 else "int"
    qformat = "float-quantized" if is_fp8 else "int-quantized"
    return {
        "config_groups": {
            "group_0": {
                "input_activations": {
                    "dynamic": True,
                    "group_size": None,
                    "num_bits": 8,
                    "observer": "minmax",
                    "observer_kwargs": {},
                    "strategy": "token",
                    "symmetric": True,
                    "type": qtype,
                },
                "output_activations": None,
                "targets": ["Linear"],
                "weights": {
                    "actorder": None,
                    "block_structure": None,
                    "dynamic": False,
                    "group_size": -1,
                    "num_bits": 8,
                    "observer": "minmax",
                    "observer_kwargs": {},
                    "strategy": "channel",
                    "symmetric": True,
                    "type": qtype,
                },
            }
        },
        "format": qformat,
        "ignore": list(plan.ignore),
        "kv_cache_scheme": None,
        "quant_method": "compressed-tensors",
        "quantization_status": "compressed",
    }


def write_index(save_dir: str | Path, weight_map: Dict[str, str]) -> None:
    root = Path(save_dir)
    index = {"metadata": {}, "weight_map": dict(weight_map)}
    (root / "model.safetensors.index.json").write_text(
        json.dumps(index, indent=2) + "\n", encoding="utf-8"
    )


def write_config(
    *,
    model_dir: str,
    save_dir: str | Path,
    quantization_config: Dict[str, Any],
    config_object: Any = None,
    section: str = "quantization_config",
    normalize_config_fields: bool = True,
    config_hook: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> None:
    """Write ``config.json`` with this pack's quantization metadata.

    The source JSON is preserved verbatim apart from the runtime fields the
    MoE-Quant packer also normalises (``use_cache`` / ``ep_size`` /
    ``n_routed_experts`` / ``head_dim``), so this pack stays metadata-compatible
    with the reference slimquant packs.

    ``section`` is the metadata key the runtime reads: ``quantization_config``
    for Kimi-style packs, ``compression_config`` for Qwen3.8-Flash-Next (which
    must *not* carry a ``quantization_config`` at all).
    """
    if section not in ("quantization_config", "compression_config"):
        raise ValueError(f"unsupported config section {section!r}")
    src = Path(model_dir) / "config.json"
    if not src.is_file():
        raise FileNotFoundError(f"missing source config: {src}")
    cfg = json.loads(src.read_text(encoding="utf-8"))

    norm_text: Dict[str, Any] = {}
    if config_object is not None and hasattr(config_object, "to_dict"):
        norm_text = (config_object.to_dict() or {}).get("text_config") or {}

    if normalize_config_fields:
        cfg["use_cache"] = False
        text_cfg = cfg.get("text_config")
        if isinstance(text_cfg, dict):
            text_cfg["use_cache"] = False
            text_cfg["ep_size"] = 1
            if text_cfg.get("num_experts") is not None:
                text_cfg.setdefault("n_routed_experts", text_cfg["num_experts"])
            for key in ("head_dim", "rope_parameters", "rope_theta", "n_routed_experts"):
                if key not in text_cfg and key in norm_text:
                    text_cfg[key] = norm_text[key]
    if config_hook is not None:
        config_hook(cfg)

    for holder in (cfg, cfg.get("text_config")):
        if isinstance(holder, dict):
            holder.pop("quantization_config", None)
            holder.pop("compression_config", None)
    cfg[section] = dict(quantization_config)
    text_cfg = cfg.get("text_config")
    if isinstance(text_cfg, dict):
        text_cfg[section] = dict(quantization_config)

    (Path(save_dir) / "config.json").write_text(
        json.dumps(cfg, indent=2) + "\n", encoding="utf-8"
    )


def core_config_identity(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Return the model-class fields that a quantized pack must preserve.

    Compression metadata is intentionally excluded.  These fields select the
    Transformers/vLLM implementation and changing them can make an otherwise
    byte-compatible checkpoint run a different forward path.
    """
    text = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else {}
    return {
        "architectures": list(cfg.get("architectures") or []),
        "model_type": cfg.get("model_type"),
        "text_model_type": text.get("model_type"),
    }


def assert_core_config_identity(source_cfg: Dict[str, Any], output_cfg: Dict[str, Any]) -> None:
    """Reject a pack whose runtime model class differs from its source."""
    source_id = core_config_identity(source_cfg)
    output_id = core_config_identity(output_cfg)
    if source_id != output_id:
        raise ValueError(
            "quantized config changed the model implementation fields: "
            f"source={source_id}, output={output_id}"
        )


def copy_aux_artifacts(*, model_dir: str, save_dir: str | Path, mq_adapter: Any) -> None:
    """Copy tokenizer / modeling / processor side files next to the pack."""
    copy = getattr(mq_adapter, "copy_artifacts", None)
    if callable(copy):
        copy(model_dir, str(save_dir))
    else:  # pragma: no cover - every MoE-Quant adapter implements this
        logger.warning("adapter has no copy_artifacts(); skipping side files")


def write_manifest(
    *,
    save_dir: str | Path,
    plan: Any,
    world_size: int,
    extra: Optional[Dict[str, Any]] = None,
) -> None:
    """Human/debug manifest (not consumed by runtimes)."""
    payload = {
        "quant_method": "slimquant_w4a8",
        "config_section": "quantization_config",
        "activation_scheme": "dynamic",
        "ep_world_size": int(world_size),
        "layer_bits": {str(k): int(v) for k, v in plan.counts().items()},
        "quantized_modules": len(plan.bits),
        "ignore_rules": list(plan.ignore),
        "auto_added_ignore": list(getattr(plan, "added_ignore", []) or []),
    }
    if extra:
        payload.update(extra)
    (Path(save_dir) / "fused_rtn_manifest.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
