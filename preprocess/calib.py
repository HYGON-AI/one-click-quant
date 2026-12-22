"""Optional activation stats for Flex Smooth / AWQ-SSZ (light calib).

Default Flex transforms use a weight-side act proxy when ``use_calib_acts`` is
false. For true Flex alignment, precompute per-module act tensors and pass them
via ``--act-stats path.pt`` (a ``dict[str, Tensor]`` saved with ``torch.save``),
and set ``use_calib_acts: true`` in the recipe.

Collect real module inputs with ``python -m preprocess.collect_acts`` or use
``ActivationCollector`` with a model-specific, possibly layer-wise runner.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional
import hashlib
import json
import pickle

import torch
from loguru import logger


class ActivationCache(dict):
    def __init__(self, samples=(), *, metadata=None, statistics=None):
        super().__init__(samples)
        self.metadata = metadata or {}
        self.statistics = statistics or {}
        self.reduced_modules = set()


def checkpoint_fingerprint(directory):
    """Cheap provenance check: config, index, shard sizes and modification times."""
    root = Path(directory)
    files = [root / "config.json", *sorted(root.glob("*.safetensors.index.json")),
             *sorted(root.glob("*.safetensors"))]
    identity = [(p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in files if p.is_file()]
    if not identity or not (root / "config.json").is_file():
        raise ValueError(f"cannot fingerprint checkpoint: {directory}")
    return hashlib.sha256(json.dumps(identity).encode()).hexdigest()


class StagedActivationCache(dict):
    """Load one stage at a time: source.pt, quarot.pt, quarot+flex_awq_ssz.pt."""
    def __init__(self, directory):
        super().__init__()
        self.directory = Path(directory)
        self.caches = {}

    def for_transforms(self, transforms, layer=None):
        stage = "+".join(transforms) or "source"
        path = self.directory / (stage + ".pt")
        local = self.directory / f"layer-{layer}" / (stage + ".pt")
        if layer is not None and local.is_file():
            path = local
        if path not in self.caches:
            if len(self.caches) >= 2:
                self.caches.pop(next(iter(self.caches)))
            self.caches[path] = load_act_stats(path)
        return self.caches[path]


def load_act_stats(path: Optional[str | Path]) -> Dict[str, torch.Tensor]:
    if not path:
        return {}
    p = Path(path)
    if p.is_dir():
        return StagedActivationCache(p)
    if not p.is_file():
        raise FileNotFoundError(f"act-stats file not found: {p}")
    # Expect dict[str, Tensor] only; avoid pickle arbitrary-code execution.
    try:
        obj = torch.load(p, map_location="cpu", weights_only=True)
    except TypeError:
        # PyTorch < 2.0 has no weights_only=
        obj = torch.load(p, map_location="cpu")
    if not isinstance(obj, dict):
        raise TypeError(f"act-stats must be a dict[str, Tensor], got {type(obj)}")
    metadata = {}
    statistics = {}
    if obj.get("format") == "preprocess-activations-v1":
        metadata = obj["metadata"]
        statistics = obj.get("statistics", {})
        obj = obj["samples"]
        if not isinstance(obj, dict) or not isinstance(metadata, dict):
            raise TypeError("invalid activation cache samples/metadata")
    out = ActivationCache(metadata=metadata, statistics=statistics)
    for k, v in obj.items():
        if not isinstance(v, torch.Tensor):
            raise TypeError(f"act-stats[{k!r}] is not a Tensor")
        t = v.float().cpu()
        # channel_max collectors store [K]; Flex search expects [N, K].
        if t.dim() == 1:
            out.reduced_modules.add(str(k))
            t = t.unsqueeze(0)
        out[str(k)] = t
    logger.info("loaded act stats for {} modules from {}", len(out), p)
    return out


def has_activation_samples(cache) -> bool:
    """A staged cache is populated on demand, so its base dict stays empty."""
    if isinstance(cache, StagedActivationCache):
        return True
    reduced = getattr(cache, "reduced_modules", set())
    return any(
        name not in reduced and isinstance(value, torch.Tensor)
        and value.ndim >= 2 and value.numel() > 0
        for name, value in (cache or {}).items()
    )


def require_calibration_source(recipe, transforms, *, has_source: bool, source_options: str) -> None:
    """Reject an activation recipe before a missing source can fall back to weights."""
    required = []
    for name in transforms:
        key = "flex_smooth_quant" if name == "flex_smooth" else name
        if (recipe.get(key) or {}).get("use_calib_acts") and key not in required:
            required.append(key)
    if required and not has_source:
        raise ValueError(
            f"Recipe requires real activation samples for {', '.join(required)}. "
            f"Provide {source_options}, or choose a non-real-activation recipe "
            "with use_calib_acts: false."
        )


def real_calibration_transforms(recipe, transforms):
    """Return enabled Flex stages, using the names recorded by search results."""
    names = []
    for name in transforms:
        key = "flex_smooth_quant" if name == "flex_smooth" else name
        if (recipe.get(key) or {}).get("use_calib_acts") and key not in names:
            names.append(key)
    return names


def calibration_coverage(records, recipe, transforms):
    """Count actual samples and missing-sample fallbacks for each real-acts stage."""
    summary = {name: {"hits": 0, "missing": 0} for name in real_calibration_transforms(recipe, transforms)}
    for record in records:
        name = "flex_smooth_quant" if record.get("transform") == "flex_smooth" else record.get("transform")
        if name not in summary:
            continue
        source = record.get("source")
        if source == "activation_samples":
            summary[name]["hits"] += 1
        elif source in ("weight_proxy_fallback", "missing_calibration", "missing_calibration_on_ep_rank"):
            summary[name]["missing"] += 1
    return summary


def merge_calibration_coverage(*summaries):
    merged = {}
    for summary in summaries:
        for name, counts in (summary or {}).items():
            total = merged.setdefault(name, {"hits": 0, "missing": 0})
            for key in ("hits", "missing"):
                total[key] += int(counts.get(key, 0))
    return merged


def require_real_calibration_coverage(summary):
    """Require a real hit per enabled stage across all layers and ranks."""
    for name, counts in summary.items():
        if counts["hits"]:
            continue
        if not counts["missing"]:
            raise ValueError(
                f"{name}: no calibration searches were recorded across all layers and ranks. "
                "Check the recipe's include patterns, enabled subgraphs and selected layers."
            )
        raise ValueError(
            f"{name}: no real activation samples matched any searched module; "
            f"all {counts['missing']} searches fell back or were skipped. "
            "Check calibration data, module names, and the activation cache."
        )


def validate_act_stats_source(path, recipe, transforms) -> None:
    """Inspect activation cache files before a large staging unpack begins."""
    if not path:
        return
    root = Path(path)
    if root.is_dir():
        # The two-stage pipeline transforms all owned layers together and does
        # not set active_layer, so it can only select root-level stage files.
        files = sorted(root.glob("*.pt"))
    elif root.is_file():
        files = [root]
    else:
        raise FileNotFoundError(f"act-stats file or directory not found: {root}")
    prior = []
    stages = []
    for name in transforms:
        key = "flex_smooth_quant" if name == "flex_smooth" else name
        if (recipe.get(key) or {}).get("use_calib_acts"):
            stages.append("+".join(prior) or "source")
        prior.append(name)
    if root.is_dir():
        for stage in stages:
            if not (root / f"{stage}.pt").is_file():
                raise FileNotFoundError(
                    f"two-stage preprocess needs activation cache stage {stage}.pt at {root}"
                )
    elif len(set(stages)) > 1:
        raise ValueError("multiple real-activation stages require a staged --act-stats directory")
    if not files:
        raise FileNotFoundError(f"activation cache contains no .pt files: {root}")

    has_samples = False
    for file in files:
        try:
            try:
                payload = torch.load(file, map_location="cpu", weights_only=True, mmap=True)
            except TypeError:
                try:
                    payload = torch.load(file, map_location="cpu", weights_only=True)
                except TypeError:
                    payload = torch.load(file, map_location="cpu")
            except RuntimeError as exc:
                if "mmap can only be used" not in str(exc):
                    raise
                payload = torch.load(file, map_location="cpu", weights_only=True)
            if not isinstance(payload, dict):
                raise TypeError("expected a tensor mapping")
            if payload.get("format") == "preprocess-activations-v1":
                metadata = payload.get("metadata")
                samples = payload.get("samples")
                if not isinstance(metadata, dict) or not isinstance(samples, dict):
                    raise TypeError("invalid activation cache samples/metadata")
                if metadata.get("kind") != "input_samples":
                    raise ValueError("cache must contain input samples")
                if root.is_dir() and metadata.get("transforms", []) != ([] if file.stem == "source" else file.stem.split("+")):
                    raise ValueError("activation cache stage metadata does not match its filename")
            else:
                metadata, samples = {}, payload
            if file.stem != "source" and root.is_dir() and not metadata:
                raise ValueError("non-source activation stages require versioned metadata")
            if root.is_file() and stages:
                expected = [] if stages[0] == "source" else stages[0].split("+")
                if metadata and metadata.get("transforms", []) != expected:
                    raise ValueError("activation cache stage metadata does not match the recipe")
                if expected and not metadata:
                    raise ValueError("non-source activation stages require versioned metadata")
            for value in samples.values():
                if not isinstance(value, torch.Tensor):
                    raise TypeError("activation cache values must be tensors")
                has_samples |= value.ndim >= 2 and value.numel() > 0
        except (OSError, RuntimeError, ValueError, TypeError, KeyError, EOFError, pickle.UnpicklingError) as exc:
            raise ValueError(f"invalid activation cache {file}: {exc}") from exc
    if stages and not has_samples:
        raise ValueError(f"activation cache has no real input samples: {root}")


def select_activations(ctx, names, cfg, proxy, *, expert=None, num_experts=None):
    """Strict calibration never silently substitutes synthetic activations."""
    from preprocess.transforms.absorb import as_act_matrix

    ctx.extras["activation_statistic"] = None
    ctx.extras["activation_statistic_count"] = None
    if not cfg.get("use_calib_acts", False):
        return proxy(), "weight_proxy"
    cache = ctx.act_stats
    transforms = ctx.extras.get("applied_transforms", [])
    if isinstance(cache, StagedActivationCache):
        cache = cache.for_transforms(transforms, getattr(ctx, "active_layer", None))
    metadata = getattr(cache, "metadata", {})
    if metadata:
        if metadata.get("transforms", []) != transforms:
            raise ValueError(f"activation cache stage does not match {transforms}")
        if metadata.get("kind") != "input_samples":
            raise ValueError("Flex error search requires input samples, not reduced channel statistics")
        specs = ctx.extras.get("quant_specs")
        if specs is not None and (transforms or metadata.get("quant_specs_hash")):
            from preprocess.quantization import specs_digest
            digest = ctx.extras.get("quant_specs_hash")
            if digest is None:
                digest = ctx.extras["quant_specs_hash"] = specs_digest(specs)
            if metadata.get("quant_specs_hash") != digest:
                raise ValueError("staged calibration quantization plan differs; recollect with --quant-plan")
        expected = metadata.get("provenance", {}).get("source_fingerprint")
        if expected:
            fingerprint = ctx.extras.get("source_fingerprint")
            if fingerprint is None:
                # The collector fingerprints --source-model, before MXFP4 unpack.
                source = ctx.extras.get("source_model_dir") or ctx.model_dir
                fingerprint = ctx.extras["source_fingerprint"] = checkpoint_fingerprint(source)
            if expected != fingerprint:
                raise ValueError("activation cache belongs to a different checkpoint revision")
    elif transforms:
        raise ValueError("unversioned activation cache cannot be reused after transforms; collect a staged cache")
    for name in names:
        if name in getattr(cache, "reduced_modules", set()):
            raise ValueError(f"{name}: reduced channel statistics are not input samples")
        value = cache.get(f"{name}::expert:{expert}") if expert is not None else cache.get(name)
        if value is None and expert is not None:
            value = cache.get(name)
            if value is not None:
                if value.dim() != 3 or value.shape[0] != num_experts:
                    raise ValueError(f"{name}: fused expert inputs require [E,T,K] or per-expert keys")
                value = value[expert]
        if value is not None:
            if value.dim() == 1:
                raise ValueError(f"{name}: reduced channel statistics are not input samples")
            value = as_act_matrix(value)
            if not torch.isfinite(value).all():
                raise ValueError(f"{name}: nonfinite calibration inputs")
            key = f"{name}::expert:{expert}" if expert is not None else name
            stats = getattr(cache, "statistics", {}).get(key, {})
            if len(value) and stats.get("count", len(value)) >= int(cfg.get("min_calib_tokens", 1)):
                statistic = cfg.get("scale_statistic", cfg.get("act_statistic", "abs_max"))
                if statistic not in ("abs_max", "abs_mean"):
                    raise ValueError(f"unsupported activation statistic: {statistic}")
                ctx.extras["activation_statistic"] = stats.get(statistic)
                ctx.extras["activation_statistic_count"] = stats.get("count")
                return value, "activation_samples"
    policy = cfg.get("calib_missing", "error")
    if policy == "skip":
        return None, "missing_calibration"
    if policy == "proxy":
        logger.warning("Explicit calibration fallback to weight proxy: {}", names)
        return proxy(), "weight_proxy_fallback"
    if policy != "error":
        raise ValueError(f"unknown calib_missing policy {policy!r}")
    raise ValueError(f"missing or insufficient calibration inputs for {names}")
