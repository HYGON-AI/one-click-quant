# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Connect reusable online calibration to the RTN weight-streaming entry."""

from __future__ import annotations

import gc
import json
import logging
from pathlib import Path

import torch

from preprocess.online.base import get_model_adapter
from preprocess.online.data import input_identity, load_samples
from preprocess.online.distributed import coordinated
from preprocess.online.engine import OnlineCalibration, memory_stage
from preprocess.transforms import TRANSFORM_REGISTRY
from .replay import RTNBackend
from .stores import DeviceWeightStore

logger = logging.getLogger(__name__)


class OnlineWeightStore(DeviceWeightStore):
    """Keep live Parameters and the store on the same storage during transforms."""

    @torch.no_grad()
    def set(self, key, value):
        destination = self.get(key)
        if value.shape != destination.shape:
            raise ValueError(f"online weight shape changed for {key}")
        destination.copy_(value)
        self.dirty.add(key)


def configure(ns, recipe):
    """Run before plan construction, output creation, or checkpoint writes."""
    if not getattr(ns, "calib_data", None):
        if any(getattr(ns, key, None) is not None for key in ("calib_adapter", "calib_model_code", "calib_max_nrmse")) or getattr(ns, "calib_trust_remote_code", False):
            raise ValueError("online calibration options require --calib-data")
        return False
    if getattr(ns, "act_stats", None):
        raise ValueError("--calib-data and --act-stats are mutually exclusive")
    if not Path(ns.calib_data).is_file():
        raise ValueError(f"calibration JSONL not found: {ns.calib_data}")
    # Global QuaRot is supported when the preprocess adapter supplies a full
    # rotation map.  Adapters that intentionally return empty maps (for
    # hyper-connection residuals) remain valid and simply skip weight rotation.
    if (recipe.get("fused") or {}).get("flex_on_globals"):
        raise ValueError("online calibration does not support fused.flex_on_globals")
    for name in recipe.get("transforms", []):
        if name.startswith("flex_"):
            name = "flex_smooth_quant" if name == "flex_smooth" else name
            recipe.setdefault(name, {})["use_calib_acts"] = True
    for name in ("calib_max_samples", "calib_max_length"):
        if getattr(ns, name) <= 0:
            raise ValueError(f"{name} must be positive")
    for name in ("calib_max_tokens", "calib_max_bytes"):
        if getattr(ns, name) < 0:
            raise ValueError(f"{name} must be nonnegative")
    if ns.dtype not in ("bfloat16", "float16", "float32"):
        raise ValueError("online calibration needs a floating compute dtype")
    if ns.calib_max_nrmse is not None:
        from preprocess.quality import QualityGate
        QualityGate(ns.calib_max_nrmse)
    return True


def prepare(ns, *, raw_config, layout, runtime, expert_range, specs):
    if layout == "layer":
        raise ValueError("online calibration requires sequential layers; independent layer-parallel layout is unsupported")
    samples = coordinated("load-calibration-data", lambda: load_samples(
        ns.calib_data, ns.model, max_samples=ns.calib_max_samples,
        max_length=ns.calib_max_length, trust_remote_code=ns.calib_trust_remote_code))
    name = ns.calib_adapter
    if not name:
        # The checkpoint/preprocess adapter selects its execution implementation;
        # there is no model-name dispatch in the scheduler.
        name = ns._preprocess_adapter_name
    adapter = coordinated("load-calibration-adapter", lambda: get_model_adapter(
        name, model_dir=ns.model, raw_config=raw_config, code_dir=ns.calib_model_code,
        dtype=getattr(torch, ns.dtype), expert_range=expert_range))
    embedding = getattr(adapter, "embedding_key", None)
    if embedding and embedding.removesuffix(".weight") in specs:
        raise ValueError("online input adapter requires floating embedding weights")
    identity = {**input_identity(samples, ns.calib_data), **adapter.identity(),
                "version": 1, "backend": "rtn-qdq-v1",
                "torch": str(torch.__version__), "device_type": runtime.device.type,
                "device_name": torch.cuda.get_device_name(runtime.device) if runtime.device.type == "cuda" else "cpu",
                **{k: getattr(ns, k) for k in ("calib_max_samples", "calib_max_length", "calib_max_tokens",
                                               "calib_max_bytes", "calib_seed", "calib_max_nrmse")}}
    ns._calibration_identity = identity
    return adapter, samples


def create_engine(ns, adapter, samples, loader, runtime, progress):
    batches = coordinated("prepare-first-layer-inputs", lambda: adapter.prepare_inputs(samples, loader, runtime.device))
    engine = OnlineCalibration(adapter, RTNBackend(ns._quant_specs, adapter=adapter), batches,
                               device=runtime.device, max_tokens=ns.calib_max_tokens,
                               max_bytes=ns.calib_max_bytes, seed=ns.calib_seed,
                               max_nrmse=ns.calib_max_nrmse)
    if progress:
        state = progress.calibration_state
        done = [i for i in progress.done if isinstance(i, int)]
        if done:
            if done != list(range(done[-1] + 1)) or state is None:
                raise ValueError("online resume needs contiguous layers and committed calibration state")
            engine.load_state_dict(state)
            if engine.next_layer != done[-1] + 1:
                raise ValueError("online resume input state does not match committed layers")
    return engine


def run_layer(*, engine, ns, runtime, loader, adapter, naming, recipe, text_config,
              session, plan, bits_map, writer, block_idx, expert_range,
              round_scale_bf16, layer_budget_bytes, write_shared, **_kwargs):
    from . import layer_io
    from .context import make_fused_ctx
    from .quant_loop import emit_bucket
    from .stores import parse_expert_id

    prefix = naming.prefixes[block_idx].rstrip(".")
    keys = layer_io.logical_tensor_keys(loader.weight_map, prefix + ".")
    owned = sorted(layer_io.restrict_to_owned(keys, prefix=prefix + ".", expert_range=expert_range,
                                              parse_expert_id=parse_expert_id))
    record_memory = []
    logger.info("online layer %s: load -> reference -> stages -> final QDQ replay -> pack", block_idx)
    def materialize():
        if layer_budget_bytes:
            sizes = layer_io.tensor_sizes(ns.model, loader.weight_map, owned)
            # The generic header helper reports packed source sizes. Execution
            # requires expanded floating weights, not the on-disk footprint.
            for key in owned:
                if key + "_packed" in loader.weight_map:
                    sizes[key] *= 2 * torch.empty((), dtype=getattr(torch, ns.dtype)).element_size()
                elif key + "_scale_inv" in loader.weight_map:
                    sizes[key] *= torch.empty((), dtype=getattr(torch, ns.dtype)).element_size()
                elif ns.dtype == "float32":
                    sizes[key] *= 2  # conservative upper bound for BF16 sources
            required = sum(sizes.values())
            if required > layer_budget_bytes:
                raise ValueError(f"online layer {block_idx} needs {required / 1024**3:.2f} GiB floating weights; "
                                 "raise --layer-budget-gb or increase EP; expert-streamed forward is not implemented")
        tensors = loader.materialize(owned)
        loader.release(owned)
        loader.clear()
        return OnlineWeightStore(tensors, runtime.device)
    with memory_stage(record_memory, "load", runtime.device):
        store = coordinated("load-layer-weights", materialize)
    ctx = make_fused_ctx(model_dir=ns.model, config={"text_config": text_config, **text_config},
                         recipe=recipe, device=runtime.device, pp_adapter=adapter,
                         rank=runtime.rank, world_size=runtime.world_size,
                         expert_range=expert_range or (0, int(text_config.get("num_experts") or 0)),
                         active_layer=block_idx, layer_ids={block_idx}, naming=naming, owned_layers={block_idx})
    ctx.extras.update(quant_specs=ns._quant_specs, quality_records=ns._quality_records,
                      quant_specs_hash=ns._quant_specs_hash,
                      applied_transforms=[], shared_ep=ns._parallel_layout == "expert")
    stages = []
    for name in recipe.get("transforms", []):
        name = "flex_smooth_quant" if name == "flex_smooth" else name
        def apply(name=name):
            ctx.extras["current_transform"] = name
            if name == "quarot":
                session.apply_layer(store, ctx, block_idx)
            else:
                TRANSFORM_REGISTRY[name]().apply(store, ctx)
        if name.startswith("flex_"):
            apply.calibration_targets = lambda name=name: TRANSFORM_REGISTRY[name]().calibration_targets(store, ctx)
        stages.append((name, apply))
    record = engine.process(block_idx, store, prefix, ctx, stages)
    record["memory"] = record_memory + record["memory"]
    with memory_stage(record["memory"], "pack", runtime.device):
        result = coordinated("pack-layer", lambda: emit_bucket(
            store=store, plan=plan, bits_map=bits_map, writer=writer, write_shared=write_shared,
            round_scale_bf16=round_scale_bf16))
    # Release the weights captured by stage callbacks before collecting cycles.
    store = ctx = None
    gc.collect()
    if runtime.device.type == "cuda":
        torch.cuda.empty_cache()
    logger.info("online layer %s: nrmse=%s peak=%.2f GiB", block_idx,
                [m["nrmse"] for m in record["quality"]],
                max(m["peak_allocated_bytes"] for m in record["memory"]) / 1024**3)
    return result


def write_report(root, gathered):
    (root / "calibration_quality.json").write_text(json.dumps({
        "scope": "per-layer floating reference versus RTN QDQ on identical quantized-prefix inputs",
        "task_accuracy": False, "deployment_kernels": False,
        "ranks": gathered,
    }, indent=2) + "\n")
