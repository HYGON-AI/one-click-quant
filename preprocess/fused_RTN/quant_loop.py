"""Fused preprocess -> RTN -> slimquant pack loop.

Two parallel layouts are supported (chosen by the checkpoint adapter):

``expert`` (Kimi-K3.1-Pro)
    Ranks split the routed experts. rank0 owns every non-expert module plus
    its expert slice; peers own only their slice.

``layer`` (Qwen3.8-Flash-Next)
    Routed experts are *fused* rank-3 tensors (``[E, out, in]``), which cannot
    be split across safetensors keys, so ranks split decoder blocks instead:
    rank ``r`` owns blocks ``i`` with ``i % world_size == r``.

Per bucket (one decoder block, or the global/MTP bucket on rank0):
  1. materialise the logical BF16 tensors (MXFP4/FP8 -> BF16);
  2. QuaRot (LN fuse + Hadamard absorb; empty for Qwen3.8 — HC residual);
  3. Flex (``flex_awq_ssz`` / ``flex_smooth_quant``), with optional real
     calibration samples;
  4. channel-wise RTN or SSZ for every planned module -> slimquant artifacts
     (rank-3 fused experts are packed per expert row);
  5. everything else is written verbatim (norms, biases, vision, ...);
  6. release the bucket and flush shards by size.

Rank0 then merges ``rank_*`` shards, writes index/config/tokenizer and verifies.
"""

from __future__ import annotations

import gc
import json
import logging
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import torch

from preprocess.calib import (
    calibration_coverage, merge_calibration_coverage,
    real_calibration_transforms, require_real_calibration_coverage,
)
from preprocess.fused_RTN import finalize, layer_io, resume, rtn
from preprocess.fused_RTN import recipe as recipe_mod
from preprocess.fused_RTN import targets
from preprocess.fused_RTN import verify as verify_mod
from preprocess.fused_RTN.context import make_fused_ctx
from preprocess.fused_RTN.ep_sync import gather_objects, sync_ep_outcome
from preprocess.fused_RTN.layer_flex import apply_layer_flex
from preprocess.fused_RTN.layer_quarot import LayerQuaRotSession
from preprocess.fused_RTN.models import (
    FusedModelPolicy,
    get_fused_policy,
    load_checkpoint_config,
    resolve_checkpoint_adapter,
)
from preprocess.fused_RTN.moe_quant_path import ensure_moe_quant_on_path
from preprocess.fused_RTN.naming import LayerNaming
from preprocess.fused_RTN.source import SafetensorsSource
from preprocess.fused_RTN.stores import DeviceWeightStore, parse_expert_id
from preprocess.fused_RTN.writer import ShardWriter
from preprocess.quantization import plan_specs

logger = logging.getLogger(__name__)


def _configure_search_context(ctx, ns, rotated):
    ctx.extras.update(
        quant_specs=ns._quant_specs, quality_records=ns._quality_records,
        applied_transforms=["quarot"] if rotated else [],
        shared_ep=ns._parallel_layout == "expert" and ctx.active_layer is not None,
    )


@dataclass
class Runtime:
    rank: int = 0
    world_size: int = 1
    local_rank: int = 0
    device: torch.device = torch.device("cpu")


# ---------------------------------------------------------------------------
# runtime / distributed
# ---------------------------------------------------------------------------
def _dist_env_present() -> bool:
    return all(k in os.environ for k in ("RANK", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT"))


def init_runtime(ns: SimpleNamespace) -> Runtime:
    torch.set_grad_enabled(False)
    use_cuda = ns.device in ("cuda", "auto") and torch.cuda.is_available()
    backend = getattr(ns, "backend", None) or ("nccl" if use_cuda else "gloo")

    if _dist_env_present() and int(os.environ.get("WORLD_SIZE", "1")) > 1:
        import torch.distributed as dist
        from datetime import timedelta

        os.environ.setdefault("TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC", "7200")
        os.environ.setdefault("TORCH_NCCL_ENABLE_MONITORING", "0")
        if not dist.is_initialized():
            dist.init_process_group(
                backend=backend,
                init_method="env://",
                timeout=timedelta(hours=6),
            )
        rank = dist.get_rank()
        world = dist.get_world_size()
        local_rank = int(os.environ.get("LOCAL_RANK", rank))
    else:
        rank, world, local_rank = 0, 1, 0

    if use_cuda:
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device("cpu")
    logger.info(
        "fused_RTN runtime: rank=%s/%s local=%s device=%s backend=%s",
        rank,
        world,
        local_rank,
        device,
        backend,
    )
    return Runtime(rank=rank, world_size=world, local_rank=local_rank, device=device)


def _dist_utils_shim():
    """The exact surface ``ep_sync`` / the transforms expect."""
    ensure_moe_quant_on_path()
    from src import dist_utils  # noqa: WPS433 — MoE-Quant library

    return dist_utils


def expert_range_for(num_experts: int, world_size: int, rank: int) -> Optional[Tuple[int, int]]:
    if world_size <= 1:
        return None
    if num_experts <= 0:
        raise ValueError("EP > 1 requires a model with routed experts")
    if num_experts % world_size != 0:
        raise ValueError(
            f"num_experts={num_experts} not divisible by EP world_size={world_size}"
        )
    per = num_experts // world_size
    return rank * per, (rank + 1) * per


def resolve_layout(
    *,
    adapter: Any,
    world_size: int,
    num_experts: int,
    requested: str = "auto",
) -> str:
    """Pick ``single`` / ``expert`` / ``layer`` parallelism for this checkpoint."""
    if requested not in ("auto", "expert", "layer"):
        raise ValueError(f"unknown --ep-layout {requested!r}")
    if world_size <= 1:
        return "single"
    preferred = requested if requested != "auto" else str(
        getattr(adapter, "ep_layout", "expert")
    )
    if preferred == "layer":
        return "layer"
    if num_experts <= 0:
        raise ValueError(
            "expert-parallel layout needs routed experts; pass --ep-layout layer "
            "for dense checkpoints"
        )
    return "expert"


def owned_layers(layer_indices: Sequence[int], world_size: int, rank: int) -> Set[int]:
    return {i for i in layer_indices if i % world_size == rank}


def _release_device_cache(runtime: Runtime) -> None:
    """Empty the allocator cache and log live/reserved device memory."""
    if runtime.device.type != "cuda":
        return
    torch.cuda.empty_cache()
    alloc = torch.cuda.memory_allocated() / 1024**3
    reserved = torch.cuda.memory_reserved() / 1024**3
    peak = torch.cuda.max_memory_allocated() / 1024**3
    logger.info(
        "device mem: alloc=%.2f reserved=%.2f peak=%.2f GiB", alloc, reserved, peak
    )


# ---------------------------------------------------------------------------
# emit one bucket (layer or global/MTP)
# ---------------------------------------------------------------------------
def emit_bucket(
    *,
    store: DeviceWeightStore,
    plan: targets.QuantPlan,
    bits_map: Dict[str, int],
    writer: ShardWriter,
    write_shared: bool = True,
    round_scale_bf16: bool = True,
) -> Tuple[int, int]:
    """Pack planned modules with their configured RTN/SSZ method.

    ``write_shared=False`` (EP peers) keeps only routed-expert tensors: every
    rank materialises and transforms the replicated modules so the expert math
    matches, but only rank0 owns their bytes in the pack (duplicate keys would
    make the merge fail, exactly like the fused GPTQ pack path).
    """
    quantized = 0
    written = 0
    specs = plan_specs(plan, round_scale_bf16)
    for module, bits in bits_map.items():
        key = plan.emit_weight_key(module)
        if not store.has(key):
            # Not owned by this rank (expert slice / other block) — packed elsewhere.
            continue
        if not write_shared and parse_expert_id(module) is None:
            store.pop(key)
            continue
        weight = store.get(key)
        spec = specs.get(module)
        if spec is None:
            raise ValueError(f"missing QuantSpec for planned module {module}")
        packed = spec.pack(
            weight,
            chunk_rows=rtn.chunk_rows_for(
                weight.shape[-1],
                budget_bytes=(32 if spec.weight_method == "ssz" else 128) * 1024**2,
            ),
        )
        writer.add(
            {key: packed["weight"], plan.scale_key(module): packed["weight_scale"]},
            bits_by_module={module: bits},
        )
        store.pop(key)
        del packed
        quantized += 1
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            # ``wdtype`` used to be a stale local from the FP8 path.  The
            # fused RTN packer already has the authoritative per-module
            # QuantSpec, so derive the diagnostic label from that instead of
            # referencing an undefined variable after the first packed tensor.
            label = "fp8" if spec.weight_method == "fp8" else f"{bits}-bit"
            logger.info(
                "  packed %s (%s): alloc=%.2f GiB",
                module,
                label,
                torch.cuda.memory_allocated() / 1024**3,
            )

    for key in list(store.names()):
        tensor = store.pop(key)
        if not write_shared and parse_expert_id(key) is None:
            del tensor
            continue
        writer.add({key: tensor})
        written += 1
    return quantized, written


# ---------------------------------------------------------------------------
# global (non-layer) tensors: embed / lm_head / norm / vision / MTP head
# ---------------------------------------------------------------------------
def write_globals(
    *,
    ns: SimpleNamespace,
    loader: layer_io.LayerLoader,
    adapter: Any,
    recipe: Dict[str, Any],
    text_config: Dict[str, Any],
    session: Optional[LayerQuaRotSession],
    flex_names: Sequence[str],
    plan: targets.QuantPlan,
    naming: LayerNaming,
    bits_map: Dict[str, int],
    writer: ShardWriter,
    runtime: Runtime,
    global_keys: Sequence[str],
    round_scale_bf16: bool,
) -> int:
    """Materialise + (optionally) QuaRot/flex + RTN + write every non-layer tensor."""
    keys = list(global_keys)
    if not keys:
        logger.warning("no non-layer tensors found; nothing to write before layers")
        return 0
    tensors = loader.materialize(keys)
    missing = [k for k in keys if k not in tensors]
    if missing:
        raise RuntimeError(f"failed to materialise {len(missing)} global keys: {missing[:8]}")
    loader.release(keys)
    loader.clear()

    store = DeviceWeightStore(tensors, runtime.device)
    del tensors
    logger.info(
        "globals: %s tensors, %.2f GiB on %s",
        len(store),
        store.total_bytes() / 1024**3,
        runtime.device,
    )

    ctx = make_fused_ctx(
        model_dir=ns.model,
        config={"text_config": text_config, **text_config},
        recipe=recipe,
        device=runtime.device,
        pp_adapter=adapter,
        rank=runtime.rank,
        world_size=runtime.world_size,
        expert_range=(0, 0),
        active_layer=None,
        layer_ids=None,
        naming=naming,
        owned_layers=None,
        globals_bucket=True,
        act_stats=getattr(ns, "_act_stats", None),
    )
    if session is not None:
        session.apply_job_non_layer(store, ctx)
    _configure_search_context(ctx, ns, session is not None)
    if flex_names and _flex_on_globals(recipe):
        apply_layer_flex(store, ctx, recipe, transform_names=list(flex_names))

    quantized, verbatim = emit_bucket(
        store=store,
        plan=plan,
        bits_map=bits_map,
        writer=writer,
        write_shared=True,
        round_scale_bf16=round_scale_bf16,
    )
    writer.flush()
    logger.info(
        "globals: quantized=%s verbatim=%s", quantized, verbatim
    )
    del store, ctx
    gc.collect()
    _release_device_cache(runtime)
    return quantized + verbatim


def _flex_on_globals(recipe: Dict[str, Any]) -> bool:
    fused = recipe.get("fused") if isinstance(recipe.get("fused"), dict) else {}
    return bool(fused.get("flex_on_globals", False))


def _recipe_weight_methods(recipe: Dict[str, Any]) -> Dict[int, str]:
    """Resolve the final weight quantizer by bit width.

    The compact ``weight_quantization`` form is deliberately optional so old
    recipes retain RTN behavior.  It accepts either ``methods: {4: ssz, 8:
    rtn}`` or direct ``4:``/``8:`` entries, plus the shorthand
    ``weight_method: ssz``.
    """
    cfg = recipe.get("weight_quantization")
    if cfg is None:
        method = recipe.get("weight_method")
        if method:
            return {4: str(method).lower(), 8: str(method).lower()}
        # A two-stage recipe may declare the deployable algorithm next to its
        # AWQ search. Carry that declaration into the fused pack when the
        # compact top-level section is absent.
        awq = recipe.get("flex_awq_ssz") or {}
        method = awq.get("weight_method")
        if method:
            bits = int(awq.get("weight_bits", 4))
            return {bits: str(method).lower()}
        return {}
    if isinstance(cfg, str):
        return {4: cfg.lower(), 8: cfg.lower()}
    if not isinstance(cfg, dict):
        raise ValueError("recipe.weight_quantization must be a mapping or string")
    raw = cfg.get("methods", cfg)
    if isinstance(raw, str):
        return {4: raw.lower(), 8: raw.lower()}
    if not isinstance(raw, dict):
        raise ValueError("recipe.weight_quantization.methods must be a mapping")
    out = {}
    for bits, method in raw.items():
        if str(bits) not in ("4", "8"):
            continue
        out[int(bits)] = str(method).lower()
    return out


def _recipe_ssz_step(recipe: Dict[str, Any]) -> int:
    cfg = recipe.get("weight_quantization")
    if isinstance(cfg, dict) and cfg.get("ssz_step") is not None:
        return int(cfg["ssz_step"])
    return int((recipe.get("flex_awq_ssz") or {}).get("ssz_step", 10))


# ---------------------------------------------------------------------------
# per-layer
# ---------------------------------------------------------------------------
def run_layer(
    *,
    ns: SimpleNamespace,
    runtime: Runtime,
    loader: layer_io.LayerLoader,
    adapter: Any,
    naming: LayerNaming,
    recipe: Dict[str, Any],
    text_config: Dict[str, Any],
    session: Optional[LayerQuaRotSession],
    flex_names: Sequence[str],
    plan: targets.QuantPlan,
    bits_map: Dict[str, int],
    writer: ShardWriter,
    block_idx: int,
    expert_range: Optional[Tuple[int, int]],
    round_scale_bf16: bool,
    size_cache: Optional[Dict[str, int]] = None,
    layer_budget_bytes: int = 0,
    write_shared: bool = True,
    model_policy: Optional[FusedModelPolicy] = None,
) -> Tuple[int, int]:
    """Pack one decoder block, streaming it in size-bounded groups when needed.

    Transform dependencies stay together. A model policy may identify untouched
    tensors that can bypass Flex and stream directly into RTN. Unknown dependency
    graphs and rotations keep the conservative whole-block requirement.
    """
    prefix = naming.prefixes[block_idx]
    keys = sorted(layer_io.logical_tensor_keys(loader.weight_map, prefix))
    owned = layer_io.restrict_to_owned(
        keys, prefix=prefix, expert_range=expert_range, parse_expert_id=parse_expert_id
    )
    if not owned:
        return 0, 0

    sizes = layer_io.tensor_sizes(
        str(ns.model), loader.weight_map, owned, cache=size_cache
    )
    groups = layer_io.plan_groups(owned, sizes, budget_bytes=int(layer_budget_bytes))
    passive_keys: Set[str] = set()
    if len(groups) > 1:
        if session is None and flex_names:
            policy = model_policy if model_policy is not None else FusedModelPolicy()
            active, passive = policy.split_preprocess_keys(
                owned, recipe, flex_names, preprocess_adapter_name=adapter.name
            )
            active_bytes = sum(sizes[k] for k in active)
            if passive and active_bytes <= layer_budget_bytes:
                passive_keys = set(passive)
                groups = ([active] if active else []) + layer_io.plan_groups(
                    passive, sizes, budget_bytes=int(layer_budget_bytes)
                )
                logger.info(
                    "layer %s: Flex dependencies %.2f GiB kept together; "
                    "%s passthrough tensors stream directly into RTN",
                    block_idx, active_bytes / 1024**3, len(passive),
                )
        if session is not None or (flex_names and not passive_keys):
            raise ValueError(
                f"layer {block_idx} needs {sum(sizes.values()) / 1024**3:.1f} GiB but the "
                f"budget is {int(layer_budget_bytes) / 1024**3:.1f} GiB; streaming a block "
                "requires all transform dependencies together. Only tensors "
                "declared safe by the model policy can bypass Flex. Raise --layer-budget-gb "
                "to fit the dependencies or drop the transforms."
            )
        logger.info(
            "layer %s: %.1f GiB in %s tensors -> %s streamed group(s)",
            block_idx,
            sum(sizes.values()) / 1024**3,
            len(owned),
            len(groups),
        )

    def _run_group(group: Sequence[str]) -> Tuple[int, int]:
        return _run_layer_group(
            ns=ns,
            runtime=runtime,
            loader=loader,
            adapter=adapter,
            naming=naming,
            recipe=recipe,
            text_config=text_config,
            session=session,
            flex_names=[] if set(group) <= passive_keys else flex_names,
            plan=plan,
            bits_map=bits_map,
            writer=writer,
            block_idx=block_idx,
            expert_range=expert_range,
            round_scale_bf16=round_scale_bf16,
            group=list(group),
            write_shared=write_shared,
        )

    total_q = total_w = 0
    for group in groups:
        q, w = _run_group(group)
        total_q += q
        total_w += w
    return total_q, total_w


def _run_layer_group(
    *,
    ns: SimpleNamespace,
    runtime: Runtime,
    loader: layer_io.LayerLoader,
    adapter: Any,
    naming: LayerNaming,
    recipe: Dict[str, Any],
    text_config: Dict[str, Any],
    session: Optional[LayerQuaRotSession],
    flex_names: Sequence[str],
    plan: targets.QuantPlan,
    bits_map: Dict[str, int],
    writer: ShardWriter,
    block_idx: int,
    expert_range: Optional[Tuple[int, int]],
    round_scale_bf16: bool,
    group: List[str],
    write_shared: bool = True,
) -> Tuple[int, int]:
    owned = list(group)
    tensors = loader.materialize(owned)
    loader.release(owned)
    loader.clear()
    if not tensors:
        logger.warning("layer %s: materialised 0 tensors", block_idx)
        return 0, 0

    materialized_bytes = sum(t.numel() * t.element_size() for t in tensors.values())
    logger.info(
        "layer %s: materialised %s tensors (%.2f GiB)",
        block_idx,
        len(tensors),
        materialized_bytes / 1024**3,
    )
    store = DeviceWeightStore(tensors, runtime.device)
    del tensors

    ctx = make_fused_ctx(
        model_dir=ns.model,
        config={"text_config": text_config, **text_config},
        recipe=recipe,
        device=runtime.device,
        pp_adapter=adapter,
        rank=runtime.rank,
        world_size=runtime.world_size,
        expert_range=expert_range or (0, int(text_config.get("num_experts") or 0)),
        active_layer=block_idx,
        layer_ids={block_idx},
        naming=naming,
        owned_layers={block_idx},
        act_stats=getattr(ns, "_act_stats", None),
    )
    if session is not None:
        session.apply_layer(store, ctx, block_idx)
    _configure_search_context(ctx, ns, session is not None)
    if flex_names:
        apply_layer_flex(store, ctx, recipe, transform_names=list(flex_names))

    resident_gib = store.total_bytes() / 1024**3
    quantized, written = emit_bucket(
        store=store,
        plan=plan,
        bits_map=bits_map,
        writer=writer,
        write_shared=write_shared,
        round_scale_bf16=round_scale_bf16,
    )
    logger.info(
        "layer %s: quantized=%s verbatim=%s resident=%.2f GiB (rank=%s)",
        block_idx,
        quantized,
        written,
        resident_gib,
        runtime.rank,
    )
    del store, ctx
    gc.collect()
    _release_device_cache(runtime)
    return quantized, written


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def run_fused(ns: SimpleNamespace) -> None:
    resumable = bool(getattr(ns, "resume", False))
    recipe_mod.assert_save_dir_policy(
        ns.save_dir, model_dir=ns.model, overwrite=bool(ns.overwrite_save_dir), resume=resumable,
    )
    if resumable and not ns.dry_run and recipe_mod.is_global_rank0():
        with resume.output_lock(Path(ns.save_dir)):
            return _run_fused(ns, resumable)
    return _run_fused(ns, resumable)


def _run_fused(ns: SimpleNamespace, resumable: bool) -> None:
    if getattr(ns, "quant_plan_out", None) and not ns.dry_run:
        raise ValueError("--quant-plan-out requires --dry-run")
    recipe = recipe_mod.load_recipe(ns.preprocess_recipe)
    if getattr(ns, "no_quarot", False):
        recipe["transforms"] = [n for n in recipe_mod.transform_names(recipe) if n != "quarot"]
        recipe.pop("quarot", None)
    from preprocess.fused_RTN import online
    from preprocess.online.distributed import coordinated
    automatic_calibration = online.configure(ns, recipe)
    transform_names = recipe_mod.validate_recipe(recipe)
    track_real_acts = bool(real_calibration_transforms(recipe, transform_names))
    if not ns.dry_run:
        from preprocess.calib import require_calibration_source

        require_calibration_source(
            recipe, transform_names,
            has_source=automatic_calibration or bool(getattr(ns, "act_stats", None)),
            source_options="--calib-data or --act-stats with real activation samples",
        )
    recipe_mod.assert_tp_one(getattr(ns, "tp_size", 1))

    ensure_moe_quant_on_path()

    model_dir = str(ns.model)
    raw_cfg = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
    text_config = raw_cfg.get("text_config") or raw_cfg
    num_layers = int(text_config.get("num_hidden_layers") or 0)
    num_experts = int(text_config.get("num_experts") or 0)
    if num_layers <= 0:
        raise ValueError("text_config.num_hidden_layers is missing/invalid")

    runtime = init_runtime(ns)

    source = SafetensorsSource(model_dir)
    weight_map = source.load_index()
    all_logical = layer_io.logical_source_keys(weight_map)

    config = load_checkpoint_config(model_dir)
    ckpt_adapter = resolve_checkpoint_adapter(config, model_dir=model_dir)
    if automatic_calibration and ns.calib_model_code and hasattr(ckpt_adapter, "set_runtime_code"):
        ckpt_adapter.set_runtime_code(ns.calib_model_code)
    # ``pack_bridge`` writes the pack with ``prepare_config(config, 1)``: EP only
    # slices routed experts during quantisation, it is not recorded in the
    # checkpoint metadata (the reference slimquant packs also say ep_size=1).
    ckpt_adapter.prepare_config(config, 1)

    naming = LayerNaming.from_adapter(ckpt_adapter, num_layers)
    buckets = naming.bucketize(all_logical)
    global_keys = sorted(buckets.get(None, []))
    logger.info(
        "naming: %s layer prefix(es), %s global tensor(s) (embed/MTP/vision/...)",
        naming.num_layers,
        len(global_keys),
    )

    weight_dtype = str(getattr(ns, "weight_dtype", "int8") or "int8").lower()
    pack_format = str(getattr(ns, "pack_format", "slimquant") or "slimquant")
    model_policy = get_fused_policy(ckpt_adapter)
    model_policy.configure_fused_recipe(
        recipe, bits=int(ns.bits), activation_bits=int(ns.activation_bits),
        pack_format=pack_format, weight_dtype=weight_dtype,
    )
    model_metadata = model_policy.manifest_metadata()
    leaves = targets.QUANTIZABLE_LEAVES | set(model_policy.additional_quantizable_leaves)
    leaf_patterns = model_policy.additional_quantizable_leaf_patterns
    refs = targets.module_refs_from_keys(all_logical, leaves=leaves, leaf_patterns=leaf_patterns)
    if weight_dtype == "fp8" and pack_format != "compressed-tensors":
        raise ValueError(
            "FP8 weights require --pack-format compressed-tensors "
            f"(got {pack_format!r})"
        )
    plan = targets.build_quant_plan(
        refs,
        mq_adapter=ckpt_adapter,
        user_ignore=ns.ignore,
        force_int8=ns.force_int8,
        default_bits=int(ns.bits),
        activation_bits=int(ns.activation_bits),
        reconcile_ignore=bool(ns.reconcile_ignore),
        weight_dtype=weight_dtype,
        leaves=leaves,
        leaf_patterns=leaf_patterns,
        weight_methods=_recipe_weight_methods(recipe),
        ssz_step=_recipe_ssz_step(recipe),
        protected_rules=(
            list(getattr(model_policy, "protected_module_rules", ()))
            + list(getattr(ns, "protect", None) or [])
        ),
    )
    if not plan.bits:
        raise ValueError(
            "no modules selected for quantization: check --ignore / --force_int8 "
            "and the checkpoint naming"
        )

    present_modules = sorted({ref.module for ref in refs})
    # Validate metadata before writing any weights, including in --dry-run.
    planned_qconfig = finalize.build_quantization_config(
        plan, activation_bits=int(ns.activation_bits), adapter=ckpt_adapter,
        present_modules=present_modules, pack_format=pack_format,
        weight_dtype=plan.weight_dtype,
    )
    bits_buckets: Dict[Optional[int], Dict[str, int]] = plan.bucketize(naming)
    round_scale_bf16 = bool(
        getattr(ns, "round_scale_bf16", None)
        if getattr(ns, "round_scale_bf16", None) is not None
        else getattr(ckpt_adapter, "round_scale_bf16", True)
    )

    logger.info(
        "plan: %s quantized module(s) %s weight_dtype=%s; bare fused experts=%s; "
        "ignore rules=%s (+%s auto)",
        len(plan.bits),
        {f"{k}-bit": v for k, v in plan.counts().items()},
        plan.weight_dtype,
        len(plan.bare_modules),
        len(plan.ignore),
        len(plan.added_ignore),
    )
    for bits in sorted({b for b in plan.bits.values()}):
        sample = [m for m, b in plan.bits.items() if b == bits][:3]
        logger.info("  %s-bit examples: %s", bits, sample)

    if ns.dry_run:
        if getattr(ns, "quant_plan_out", None):
            output = Path(ns.quant_plan_out).resolve()
            if Path(model_dir).resolve() in output.parents:
                raise ValueError("quant-plan-out must be outside the source checkpoint")
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps({"quant_specs": {
                m: asdict(s) for m, s in plan_specs(plan, round_scale_bf16).items()
            }}, indent=2) + "\n")
        print(json.dumps(
            {
                "quantized_modules": len(plan.bits),
                "weight_dtype": plan.weight_dtype,
                "pack_format": pack_format,
                "bits": {str(k): v for k, v in plan.counts().items()},
                "fp8_modules": len(plan.bits) if plan.weight_dtype == "fp8" else 0,
                "int_modules": 0 if plan.weight_dtype == "fp8" else len(plan.bits),
                "bare_fused_modules": len(plan.bare_modules),
                "ignore_rules": plan.ignore,
                "auto_added_ignore": plan.added_ignore,
                "quantized_module_names": sorted(plan.bits),
                **model_metadata,
                "transforms": transform_names,
                "online_calibration": automatic_calibration,
                "quant_specs": {m: asdict(s) for m, s in plan_specs(plan, round_scale_bf16).items()},
                "compression_config": planned_qconfig,
                "examples": {str(b): sorted(m for m, x in plan.bits.items() if x == b)[:10]
                             for b in sorted(set(plan.bits.values()))},
            },
            indent=2,
        ))
        return

    from preprocess.calib import has_activation_samples, load_act_stats, require_calibration_source

    ns._act_stats = load_act_stats(getattr(ns, "act_stats", None))
    require_calibration_source(
        recipe, transform_names,
        has_source=automatic_calibration or has_activation_samples(ns._act_stats),
        source_options="--calib-data or --act-stats with real activation samples",
    )
    ns._quant_specs = plan_specs(plan, round_scale_bf16)
    if automatic_calibration:
        from preprocess.quantization import specs_digest
        ns._quant_specs_hash = specs_digest(ns._quant_specs)
    ns._quality_records = []
    dist_utils = _dist_utils_shim()
    layout = resolve_layout(
        adapter=ckpt_adapter,
        world_size=runtime.world_size,
        num_experts=num_experts,
        requested=str(getattr(ns, "ep_layout", "auto") or "auto"),
    )
    ns._parallel_layout = layout
    execution_adapter = samples = None
    if automatic_calibration:
        from preprocess.adapters import resolve_adapter_name
        ns._preprocess_adapter_name = resolve_adapter_name(recipe)
        execution_adapter, samples = online.prepare(
            ns, raw_config=raw_cfg, layout=layout, runtime=runtime,
            expert_range=expert_range_for(num_experts, runtime.world_size, runtime.rank)
            if layout == "expert" else None, specs=ns._quant_specs)
    root = Path(ns.save_dir)
    if runtime.world_size > 1:
        dist_utils.barrier()
    already_complete = False
    if resumable:
        def start_resume():
            if runtime.rank != 0:
                return
            return resume.start(root, resume.signature(
                ns, recipe, plan, weight_map, runtime.world_size, layout, round_scale_bf16,
            ))
        # Only rank zero reads the job state under the lock. All ranks must
        # take the same branch even when filesystem metadata is cached.
        complete = coordinated("start-resume", start_resume)
        already_complete = gather_objects(complete, dist_utils)[0]
    else:
        def prepare_output():
            recipe_mod.prepare_save_dir(ns.save_dir, model_dir=model_dir, overwrite=bool(ns.overwrite_save_dir))
        if automatic_calibration:
            coordinated("prepare-output", prepare_output)
        else:
            prepare_output()
    if runtime.world_size > 1:
        dist_utils.barrier()
    if already_complete:
        def verify_complete():
            if runtime.rank != 0:
                return
            if ns.verify:
                verify_mod.verify_packed(
                    root, require_quant_method=planned_qconfig["quant_method"],
                    expect_weight_dtype=plan.weight_dtype,
                    quantized_modules=set(plan.bits) if not ns.max_layers else None,
                    source_keys=all_logical if not ns.max_layers else None,
                    quantized_weight_keys=plan.weight_key,
                )
            resume.finish(root, runtime.world_size)
            logger.info("fused_RTN already complete -> %s", root)
        coordinated("verify-complete", verify_complete)
        if runtime.world_size > 1:
            torch.distributed.barrier()
            torch.distributed.destroy_process_group()
        return

    expert_range: Optional[Tuple[int, int]] = None
    if layout == "expert":
        expert_range = expert_range_for(num_experts, runtime.world_size, runtime.rank)
        logger.info(
            "parallel layout: expert (rank %s owns experts [%s, %s) of %s)",
            runtime.rank,
            expert_range[0],
            expert_range[1],
            num_experts,
        )
    else:
        logger.info("parallel layout: %s", layout)

    pp_adapter = None
    from preprocess.adapters import get_adapter, resolve_adapter_name  # noqa: WPS433

    pp_adapter = get_adapter(resolve_adapter_name(recipe))
    logger.info("preprocess adapter: %s", pp_adapter.name)

    flex_names = recipe_mod.flex_transform_names(recipe)
    want_quarot = "quarot" in transform_names
    session: Optional[LayerQuaRotSession] = None
    if want_quarot:
        session = LayerQuaRotSession(
            pp_adapter=pp_adapter,
            text_config=text_config,
            recipe=recipe,
            device=runtime.device,
            rank=runtime.rank,
            world_size=runtime.world_size,
        )
    logger.info(
        "fused_RTN %s: layers=%s experts=%s quarot=%s flex=%s device=%s parallel=%s",
        recipe_mod.FUSED_PHASE,
        num_layers,
        num_experts,
        want_quarot,
        flex_names,
        runtime.device,
        layout,
    )

    pack_out = (
        Path(ns.save_dir) / f"rank_{runtime.rank}"
        if runtime.world_size > 1 or resumable
        else Path(ns.save_dir)
    )
    writer = ShardWriter(pack_out, max_shard_bytes=int(ns.max_shard_size_mb) * 1024**2)
    loader = layer_io.LayerLoader(
        model_dir=model_dir,
        weight_map=weight_map,
        mq_adapter=ckpt_adapter,
        dtype=getattr(torch, ns.dtype),
        device=runtime.device,
    )

    max_layers = int(ns.max_layers) if int(ns.max_layers or 0) > 0 else num_layers
    max_layers = min(max_layers, num_layers)
    layer_indices = list(range(max_layers))
    if layout == "layer":
        my_layers = sorted(owned_layers(layer_indices, runtime.world_size, runtime.rank))
        logger.info("rank %s packs layers %s", runtime.rank, my_layers)
    else:
        my_layers = layer_indices

    layer_shared_writes = layout == "layer" or runtime.rank == 0
    size_cache: Dict[str, int] = {}
    layer_budget_bytes = int(float(getattr(ns, "layer_budget_gb", 24.0)) * 1024**3)
    phase_err: Optional[Exception] = None
    progress = None
    if resumable:
        progress = resume.restore_rank_progress(
            writer, plan, require_coverage=track_real_acts and not automatic_calibration,
        )
    prior_coverage = progress.calibration_coverage if progress else None
    calibration = None
    if automatic_calibration:
        if progress:
            boundaries = gather_objects([i for i in progress.done if isinstance(i, int)], dist_utils)
            if any(b != boundaries[0] for b in boundaries):
                raise ValueError("EP online resume boundaries differ across ranks; restart in a clean output directory")
        calibration = coordinated("initialize-online-calibration", lambda: online.create_engine(
            ns, execution_adapter, samples, loader, runtime, progress))
    local_quantized = len(writer.layer_bits)
    try:
        def emit_globals():
            if runtime.rank != 0 or (progress and "globals" in progress.done):
                return 0
            count = write_globals(
                ns=ns,
                loader=loader,
                adapter=pp_adapter,
                recipe=recipe,
                text_config=text_config,
                session=session,
                flex_names=flex_names,
                plan=plan,
                naming=naming,
                bits_map=bits_buckets.get(None, {}),
                writer=writer,
                runtime=runtime,
                global_keys=global_keys,
                round_scale_bf16=round_scale_bf16,
            )
            if progress:
                if track_real_acts and not automatic_calibration:
                    current = calibration_coverage(ns._quality_records, recipe, transform_names)
                    progress.commit("globals", coverage=merge_calibration_coverage(prior_coverage, current))
                else:
                    progress.commit("globals")
            return count
        local_quantized += coordinated("write-globals", emit_globals) if automatic_calibration else emit_globals()
        for block_idx in my_layers:
            if progress and block_idx in progress.done:
                continue
            layer_runner = online.run_layer if automatic_calibration else run_layer
            q, _ = layer_runner(
                **({"engine": calibration} if automatic_calibration else {}),
                ns=ns,
                runtime=runtime,
                loader=loader,
                adapter=pp_adapter,
                naming=naming,
                recipe=recipe,
                text_config=text_config,
                session=session,
                flex_names=flex_names,
                plan=plan,
                bits_map=bits_buckets.get(block_idx, {}),
                writer=writer,
                block_idx=block_idx,
                expert_range=expert_range,
                round_scale_bf16=round_scale_bf16,
                size_cache=size_cache,
                layer_budget_bytes=layer_budget_bytes,
                # block-parallel: every rank owns whole decoder blocks and must
                # write them; expert-parallel keeps replicated shared modules
                # on rank0 only.
                write_shared=layer_shared_writes,
                model_policy=model_policy,
            )
            local_quantized += q
            if progress:
                if automatic_calibration:
                    coordinated("commit-calibration-layer", lambda: progress.commit(
                        block_idx, calibration=calibration.state_dict()))
                elif track_real_acts:
                    current = calibration_coverage(ns._quality_records, recipe, transform_names)
                    progress.commit(block_idx, coverage=merge_calibration_coverage(prior_coverage, current))
                else:
                    progress.commit(block_idx)
        writer.flush()
        logger.info(
            "rank %s: packed %s local modules -> %s",
            runtime.rank,
            local_quantized,
            pack_out,
        )
    except Exception as e:  # noqa: BLE001 - EP-synced below
        logger.exception("rank %s: pack phase failed", runtime.rank)
        phase_err = e
    finally:
        loader.clear()
        del loader
        if session is not None:
            del session
        gc.collect()
        if runtime.device.type == "cuda":
            torch.cuda.empty_cache()

    sync_ep_outcome(phase_err, dist_utils)

    # -- local weight map, gather bit map ----------------------------------
    finalize.dump_rank_weight_map(writer)
    local_bits = dict(writer.layer_bits)
    gathered_bits = gather_objects(local_bits, dist_utils)
    gathered_quality = gather_objects(ns._quality_records, dist_utils)
    gathered_calibration = gather_objects(calibration.records, dist_utils) if calibration else None
    if track_real_acts:
        if calibration:
            local_searches = [search for layer in calibration.records for search in layer.get("searches", [])]
            local_coverage = calibration_coverage(local_searches, recipe, transform_names)
        elif progress:
            local_coverage = progress.calibration_coverage or {}
        else:
            local_coverage = calibration_coverage(ns._quality_records, recipe, transform_names)
        all_coverage = gather_objects(local_coverage, dist_utils)
        require_real_calibration_coverage(merge_calibration_coverage(*all_coverage))
    layer_bits: Dict[str, int] = {}
    for part in gathered_bits:
        for mod, bits in (part or {}).items():
            prev = layer_bits.get(mod)
            if prev is not None and prev != bits:
                raise ValueError(f"layer_bits conflict for {mod}: {prev} vs {bits}")
            layer_bits[mod] = int(bits)

    del writer, progress
    gc.collect()

    # -- rank0: merge + metadata + verify ----------------------------------
    phase_err = None
    try:
        if runtime.rank == 0:
            if max_layers == num_layers:
                _assert_complete(plan, layer_bits)
            else:
                logger.warning(
                    "--max-layers=%s < %s: this pack is a SMOKE artifact and is not "
                    "loadable as a full model",
                    max_layers,
                    num_layers,
                )
            weight_map_out = finalize.merge_ranks(
                ns.save_dir, world_size=runtime.world_size, resumable=resumable
            )
            finalize.write_index(ns.save_dir, weight_map_out)
            qconfig = planned_qconfig
            if plan.weight_dtype == "fp8":
                ckpt_adapter._ple_embedding_dtype = "fp8_e4m3"
            # side files first: a verbatim copy must never clobber the pack's
            # own config.json (which carries the quantization metadata).
            finalize.copy_aux_artifacts(
                model_dir=model_dir, save_dir=ns.save_dir, mq_adapter=ckpt_adapter
            )
            finalize.write_config(
                model_dir=model_dir,
                save_dir=ns.save_dir,
                quantization_config=qconfig,
                config_object=config,
                section=str(
                    getattr(ckpt_adapter, "quant_config_section", "quantization_config")
                ),
                normalize_config_fields=bool(
                    getattr(ckpt_adapter, "normalize_config_fields", True)
                ),
                config_hook=getattr(ckpt_adapter, "adjust_config", None),
            )
            # The compression section may be added or rewritten, but the
            # runtime model class must remain the one used by the source
            # checkpoint.  This catches accidental packing from a converted
            # qwen4_exp staging copy when the requested source is qwen4_moe.
            output_cfg = json.loads(
                (Path(ns.save_dir) / "config.json").read_text(encoding="utf-8")
            )
            finalize.assert_core_config_identity(raw_cfg, output_cfg)
            finalize.write_manifest(
                save_dir=ns.save_dir,
                plan=plan,
                world_size=runtime.world_size,
                extra={
                    "quant_method": qconfig.get("quant_method"),
                    "pack_format": pack_format,
                    "weight_dtype": plan.weight_dtype,
                    "format": qconfig.get("format"),
                    "layers": max_layers,
                    "parallel_layout": layout,
                    "expert_split": expert_range is not None,
                    "round_scale_bf16": round_scale_bf16,
                    "source_config_identity": finalize.core_config_identity(raw_cfg),
                    "weight_methods": dict(plan.weight_methods),
                    "ssz_steps": dict(plan.ssz_steps),
                    "config_section": getattr(ckpt_adapter, "quant_config_section", "quantization_config"),
                    **model_metadata,
                    "preprocess_recipe": str(ns.preprocess_recipe),
                    "transforms": transform_names,
                    "act_stats": getattr(ns, "act_stats", None),
                    **({"online_calibration": ns._calibration_identity} if automatic_calibration else {}),
                },
            )
            (Path(ns.save_dir) / "preprocess_quality.json").write_text(json.dumps({
                "search_version": 3,
                "quantizer": "rtn_or_ssz",
                "records": [record for part in gathered_quality for record in part],
                "resumed": bool(resumable),
                "scope": "searches executed in this invocation; not end-to-end task accuracy",
            }, indent=2) + "\n")
            if automatic_calibration:
                online.write_report(Path(ns.save_dir), gathered_calibration)
            if ns.verify:
                verify_keys = all_logical
                if max_layers < num_layers:
                    # SMOKE artifact: only the processed blocks exist, so the
                    # "every source key is covered" check is scoped to them.
                    done = set(naming.prefixes[:max_layers])
                    verify_keys = {
                        k
                        for k in all_logical
                        if naming.layer_of(k) is None or k.startswith(tuple(done))
                    }
                verify_mod.verify_packed(
                    ns.save_dir,
                    source_keys=verify_keys,
                    quantized_modules=set(layer_bits),
                    require_quant_method=str(
                        qconfig.get("quant_method") or "slimquant_w4a8"
                    ),
                    extra_prefixes=getattr(ckpt_adapter, "_extra_prefixes", None),
                    quantized_weight_keys={
                        m: plan.emit_weight_key(m) for m in plan.bits
                    },
                    expect_weight_dtype=plan.weight_dtype,
                )
            if resumable:
                resume.finish(root, runtime.world_size)
            logger.info("fused_RTN packed OK -> %s", ns.save_dir)
    except Exception as e:  # noqa: BLE001
        logger.exception("rank %s: finalize phase failed", runtime.rank)
        phase_err = e
    sync_ep_outcome(phase_err, dist_utils)

    if runtime.world_size > 1:
        import torch.distributed as dist

        dist.barrier()
        dist.destroy_process_group()


def _assert_complete(plan: targets.QuantPlan, layer_bits: Dict[str, int]) -> None:
    """Every planned module must have been packed exactly once (EP-complete)."""
    planned = set(plan.bits)
    actual = set(layer_bits)
    missing = sorted(planned - actual)
    unexpected = sorted(actual - planned)
    if missing or unexpected:
        details = []
        if missing:
            details.append(f"missing={len(missing)} ({', '.join(missing[:5])})")
        if unexpected:
            details.append(f"unexpected={len(unexpected)} ({', '.join(unexpected[:5])})")
        raise ValueError("incomplete fused RTN pack: " + "; ".join(details))
    logger.info("assert_complete OK: %s modules match the plan", len(actual))
