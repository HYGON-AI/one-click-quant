"""Flex SmoothQuant-style alpha/beta search + NormLinear absorb."""

from __future__ import annotations

from typing import Dict, List, Tuple

import torch
from loguru import logger

from preprocess.calib import select_activations
from preprocess.quantization import QuantSpec, module_spec, quantize_int8_sym
from preprocess.transforms.search import record_search, search_scales
from preprocess.io import WeightStore
from preprocess.transforms.absorb import (
    absorb_gemma_tied_hc,
    absorb_fused_gate_up_down,
    absorb_mla_ov,
    absorb_norm_linear,
    absorb_up_down,
    compute_weight_channel_max,
    expand_module_globs,
    module_name_from_weight,
    match_include,
    require_float_weight,
    scale_last_dim,
)
from preprocess.transforms.base import PreprocessContext, PreprocessTransform
from preprocess.transforms.subgraph import Subgraph, resolve_subgraphs


def _shared_status(ctx, payload):
    if not ctx.extras.get("shared_ep"):
        return [payload]
    import torch.distributed as dist
    gathered = [None] * dist.get_world_size()
    dist.all_gather_object(gathered, payload)
    return gathered


_quant_int8_sym = quantize_int8_sym


@torch.no_grad()
def search_alpha_beta(act, weight, search_step=0.1):
    result = search_scales(act, [(weight, QuantSpec())], search_step=search_step)
    return result.alpha, result.beta, result.error


def _default_act_proxy(weight: torch.Tensor) -> torch.Tensor:
    """Weight-only proxy activations: |W| column max as fake act max ``[1, K]``."""
    k = weight.shape[-1]
    cols = weight.float().abs().reshape(-1, k).amax(dim=0).clamp(min=1e-5)
    return cols.view(1, k)


def _select_search_consumers(present: List[str], max_n: int) -> List[str]:
    """Pick a small subset for alpha/beta search (prefer non-routed experts)."""
    if max_n <= 0 or len(present) <= max_n:
        return list(present)
    preferred = [p for p in present if ".experts." not in p]
    experts = [p for p in present if ".experts." in p]
    out = list(preferred)
    remain = max_n - len(out)
    if remain > 0 and experts:
        step = max(1, len(experts) // remain)
        out.extend(experts[::step][:remain])
    if not out:
        out = present[:max_n]
    return out[:max_n]


@torch.no_grad()
def _incremental_in_channel_max(
    weights: WeightStore, modules: List[str]
) -> torch.Tensor:
    """Per-in-channel absmax over many Linears without concatenating them."""
    acc: torch.Tensor | None = None
    for mod in modules:
        key = weights.weight_key(mod)
        w = require_float_weight(weights, key, "flex_smooth")
        m = w.float().reshape(-1, w.shape[-1]).abs().amax(0).cpu()
        acc = m if acc is None else torch.maximum(acc, m)
        del w
    if acc is None:
        raise ValueError("flex_smooth: empty consumer list for channel max")
    return acc


def _hidden_rows(weight: torch.Tensor, hidden: int, hc: int, max_rows: int = 4096) -> torch.Tensor:
    """Rows whose last dim is ``hidden``, subsampling so expert stacks stay small.

    A ``hc * hidden`` weight is branch-major and is folded to ``[*, hidden]``.
    """
    last = weight.shape[-1]
    flat = weight.detach().float().reshape(-1, last)
    if last == hidden * hc:
        flat = flat.reshape(-1, hc, hidden).reshape(-1, hidden)
    elif last != hidden:
        raise ValueError(
            f"smooth row last dim {last} is neither hidden {hidden} nor hc*hidden {hidden * hc}"
        )
    n = flat.shape[0]
    if n > max_rows:
        step = n / float(max_rows)
        idx = (torch.arange(max_rows) * step).long().clamp(max=n - 1)
        flat = flat[idx]
    return flat


class FlexSmoothTransform(PreprocessTransform):
    name = "flex_smooth_quant"

    def calibration_targets(self, weights, ctx):
        cfg = ctx.recipe.get(self.name, {})
        graphs = resolve_subgraphs(weights, ctx, cfg)
        result = set()
        for graph in graphs:
            if graph.kind == "norm-linear":
                present = [s for s in graph.targets
                           if weights.weight_key(s) is not None and ctx.owns_module(s)]
                search = _select_search_consumers(present, int(cfg.get("max_search_consumers", 8)))
                result.update(search[:1])
            else:
                result.add(graph.search_target)
        return sorted(result)

    def apply(self, weights: WeightStore, ctx: PreprocessContext) -> None:
        adapter = ctx.require_adapter()
        cfg = ctx.recipe.get("flex_smooth_quant", {})
        includes: List[str] = list(cfg.get("include") or [])
        search_step = float(cfg.get("search_step", 0.1))
        use_calib = bool(cfg.get("use_calib_acts", False))
        # DeepSeek MoE post_attn_ln has 500+ expert consumers; never cat them all.
        max_search_consumers = int(cfg.get("max_search_consumers", 8))
        if not includes:
            logger.warning("flex_smooth_quant: empty include; skip")
            return

        targets = expand_module_globs(weights, includes)
        targets = [w for w in targets if ctx.owns_module(w)]
        if not targets:
            logger.warning("flex_smooth_quant: include matched 0 modules on this rank; skip")
            return
        logger.info(
            "flex_smooth_quant: {} listed seed modules (rank={}/{})",
            len(targets),
            ctx.rank,
            ctx.world_size,
        )
        self._apply_pairs(weights, ctx, cfg)
        if not use_calib:
            logger.warning("flex_smooth_quant: weight-proxy mode; no real calibration samples")

        # Resolve the same dependency graph used by calibration_targets and the
        # pair transforms.  This prevents AWQ and Smooth from disagreeing about
        # which consumers belong to a shared NormLinear group.
        graphs = resolve_subgraphs(weights, ctx, cfg)
        groups: Dict[str, List[str]] = {
            graph.source: list(graph.targets)
            for graph in graphs
            if graph.kind == "norm-linear" and graph.source is not None
        }
        skipped = 0

        done = 0
        group_sets = _shared_status(ctx, sorted(groups))
        if any(names != sorted(groups) for names in group_sets):
            raise ValueError("shared Norm groups differ across EP ranks")
        norm_style = adapter.norm_affine()
        text_cfg = ctx.text_config
        hidden = int(text_cfg.get("hidden_size") or 0)
        hc = int(text_cfg.get("hc_count") or 1)
        for norm, siblings in sorted(groups.items()):
            errors = _shared_status(ctx, None if weights.weight_key(norm) else f"missing norm {norm}")
            if any(errors):
                raise ValueError(f"invalid shared Norm group: {errors}")
            present = [s for s in siblings if weights.weight_key(s) is not None]
            partners = [
                p
                for p in adapter.hidden_smooth_partners(norm, text_cfg)
                if weights.weight_key(p) is not None and ctx.owns_module(p)
            ]
            missing = [s for s in siblings if s not in present and ctx.owns_module(s)]
            errors = _shared_status(ctx, missing)
            if any(errors):
                raise ValueError(f"{norm}: missing required consumers {errors}")
            nw = require_float_weight(weights, weights.weight_key(norm), "flex_smooth")
            tied = (
                norm_style == "gemma"
                and hc > 1
                and hidden > 0
                and nw.numel() == hidden * hc
                and (present or partners)
            )
            if tied and not partners:
                logger.warning(
                    "flex_smooth_quant: {} is hc*hidden but has no hidden-size "
                    "partner to absorb the tied scale; skip",
                    norm,
                )
                skipped += 1
                continue
            if tied:
                self._smooth_gemma_tied(
                    weights,
                    ctx,
                    norm,
                    present,
                    partners,
                    hidden=hidden,
                    hc=hc,
                    search_step=search_step,
                    use_calib=use_calib,
                )
                done += 1
                continue
            if not present:
                logger.warning("flex_smooth_quant: no consumers present for {}; skip", norm)
                continue

            search_mods = _select_search_consumers(present, max_search_consumers)
            if len(search_mods) < len(present):
                logger.info(
                    "flex_smooth: {} has {} consumers; search on {} "
                    "(prefer gate/shared), absorb all",
                    norm,
                    len(present),
                    len(search_mods),
                )
            prepared = None
            error = None
            try:
                w_max = _incremental_in_channel_max(weights, present).to(ctx.device)
                act, source = select_activations(ctx, search_mods, cfg, lambda: w_max.unsqueeze(0))
                prepared = w_max, act, source
            except Exception as exc:
                error = str(exc)
            statuses = _shared_status(ctx, (error, prepared is not None and prepared[1] is None))
            if any(status[0] is not None for status in statuses):
                raise ValueError(f"{norm}: invalid calibration/statistics {statuses}")
            w_max, act, source = prepared
            if any(status[1] for status in statuses):
                act, source = None, "missing_calibration_on_ep_rank"
            if act is None:
                record_search(ctx, norm, None, source=source)
                continue
            shared_ep = bool(ctx.extras.get("shared_ep")) and any(not ctx.owns_module(s) for s in siblings)
            consumers = []
            for module in search_mods:
                weight = require_float_weight(weights, weights.weight_key(module), "flex_smooth")
                multiplicity = 1 / ctx.world_size if shared_ep and ".experts." not in module else 1.0
                # ModelSlim's Smooth search always judges the scale with W8A8
                # QDQ. The final pack may use W4 for routed experts, but that
                # deployment choice must not change the selected Smooth scale.
                consumers.append((weight, module_spec(
                    ctx,
                    module,
                    default_bits=int(cfg.get("search_weight_bits", 8)),
                    default_weight_method="rtn",
                    use_plan=False,
                ), multiplicity))
            result = search_scales(
                act.to(ctx.device), consumers,
                search_step=search_step, weight_max=w_max,
                max_tokens=cfg.get("max_search_tokens", 2048),
                distributed=shared_ep,
                keep_first_minimum=getattr(adapter, "keep_first_search_minimum", False),
                statistic=cfg.get("scale_statistic", cfg.get("act_statistic", "abs_max")),
                act_max=ctx.extras.get("activation_statistic"),
                act_count=ctx.extras.get("activation_statistic_count"),
                alpha=cfg.get("alpha"), beta=cfg.get("beta"),
            )
            absorb_norm_linear(weights, norm, present, result.scales, norm_style=norm_style)
            record_search(ctx, norm, result, source=source, tokens=act.shape[0],
                          consumers=len(present), evaluated_consumers=len(search_mods))
            alpha, beta, mse = result.alpha, result.beta, result.error
            done += 1
            logger.info(
                "smooth {} consumers={} search_on={} alpha={:.2f} beta={:.2f} mse={:.4f}",
                norm,
                len(present),
                len(search_mods),
                alpha,
                beta,
                mse,
            )

        logger.info(
            "flex_smooth_quant absorbed {} norm groups (skipped_orphan={}, rank={})",
            done,
            skipped,
            ctx.rank,
        )

    def _apply_pairs(self, weights, ctx, cfg):
        for graph in resolve_subgraphs(weights, ctx, cfg):
            if graph.kind == "norm-linear":
                continue
            if graph.kind == "non-fusion":
                self._apply_nonfusion_pair(weights, ctx, cfg, graph)
                continue
            src, dst = graph.source, graph.search_target
            w = require_float_weight(weights, weights.weight_key(dst), "Flex pair")
            source_w = require_float_weight(weights, weights.weight_key(src), "Flex pair")
            if graph.kind == "up-down" and w.dim() == source_w.dim() == 3:
                if source_w.shape[0] != w.shape[0] or source_w.shape[1] != 2 * w.shape[2] \
                        or source_w.shape[2] != w.shape[1]:
                    raise ValueError("fused Smooth UpDown has incompatible gate/up/down layout")
                scales = []
                for expert in range(w.shape[0]):
                    act, source = select_activations(
                        ctx, [dst], cfg, lambda w=w, expert=expert: _default_act_proxy(w[expert]),
                        expert=expert, num_experts=w.shape[0],
                    )
                    if act is None:
                        scales.append(torch.ones(w.shape[-1], device=w.device))
                        record_search(ctx, dst, None, source=source, expert=expert,
                                      subgraph=graph.kind)
                        continue
                    result = search_scales(
                        act.to(ctx.device), [(w[expert], module_spec(
                            ctx, dst,
                            default_bits=int(cfg.get("search_weight_bits", 8)),
                            default_weight_method="rtn", use_plan=False,
                        ))],
                        search_step=float(cfg.get("search_step", 0.1)),
                        act_max=ctx.extras.get("activation_statistic"),
                        statistic=cfg.get("scale_statistic", cfg.get("act_statistic", "abs_max")),
                        alpha=cfg.get("alpha"), beta=cfg.get("beta"),
                        max_tokens=cfg.get("max_search_tokens", 2048),
                    )
                    scales.append(result.scales)
                    record_search(ctx, dst, result, source=source, expert=expert,
                                  subgraph=graph.kind)
                absorb_fused_gate_up_down(weights, src, dst, torch.stack(scales))
                continue
            if w.dim() != 2:
                raise ValueError("pair Smooth requires a 2D linear; use fused AWQ for stacked experts")
            act, source = select_activations(ctx, [dst], cfg, lambda: _default_act_proxy(w))
            if act is None:
                record_search(ctx, dst, None, source=source, subgraph=graph.kind)
                continue
            result = search_scales(
                act.to(ctx.device), [(w, module_spec(
                    ctx,
                    dst,
                    default_bits=int(cfg.get("search_weight_bits", 8)),
                    default_weight_method="rtn",
                    use_plan=False,
                ))],
                search_step=float(cfg.get("search_step", 0.1)),
                act_max=ctx.extras.get("activation_statistic"),
                statistic=cfg.get("scale_statistic", cfg.get("act_statistic", "abs_max")),
                alpha=cfg.get("alpha"), beta=cfg.get("beta"),
                max_tokens=cfg.get("max_search_tokens", 2048),
            )
            if graph.kind == "ov":
                absorb_mla_ov(weights, src, dst, result.scales,
                              heads=graph.metadata["heads"],
                              key_dim=graph.metadata["key_dim"],
                              value_dim=graph.metadata["value_dim"],
                              num_key_value_heads=graph.metadata.get("num_key_value_heads"),
                              group_method=graph.metadata.get("group_method"))
            elif graph.kind == "linear-linear":
                absorb_up_down(weights, src, dst, result.scales)
            elif graph.kind == "up-down":
                absorb_up_down(weights, src, dst, result.scales)
            record_search(ctx, dst, result, source=source, subgraph=graph.kind)

    @staticmethod
    def _apply_nonfusion_pair(weights, ctx, cfg, graph: Subgraph):
        sink = ctx.extras.get("nonfusion_scale_sink")
        if sink is None:
            raise ValueError(
                "FlexSmooth NonFusion requires ctx.extras['nonfusion_scale_sink']; "
                "a static checkpoint cannot absorb the inverse runtime input scale"
            )
        target = graph.search_target
        w = require_float_weight(weights, weights.weight_key(target), "NonFusion Smooth")
        act, source = select_activations(ctx, [target], cfg, lambda: _default_act_proxy(w))
        if act is None:
            record_search(ctx, target, None, source=source, subgraph=graph.kind)
            return
        result = search_scales(
            act.to(ctx.device), [(w, module_spec(ctx, target,
                default_bits=int(cfg.get("search_weight_bits", 8)),
                default_weight_method="rtn", use_plan=False))],
            search_step=float(cfg.get("search_step", 0.1)),
            act_max=ctx.extras.get("activation_statistic"),
            statistic=cfg.get("scale_statistic", cfg.get("act_statistic", "abs_max")),
            alpha=cfg.get("alpha"), beta=cfg.get("beta"),
            max_tokens=cfg.get("max_search_tokens", 2048),
        )
        weights.set(weights.weight_key(target), scale_last_dim(w, result.scales))
        sink(graph, result.scales.detach().cpu())
        record_search(ctx, target, result, source=source, subgraph=graph.kind,
                      requires_runtime_hook=True)

    def _smooth_gemma_tied(
        self,
        weights: WeightStore,
        ctx: PreprocessContext,
        norm: str,
        wide: List[str],
        hidden_mods: List[str],
        *,
        hidden: int,
        hc: int,
        search_step: float,
        use_calib: bool,
    ) -> None:
        """One hidden-channel scale, broadcast across hc branches."""
        rows = []
        for name in list(wide) + list(hidden_mods):
            key = weights.weight_key(name)
            w = require_float_weight(weights, key, "flex_smooth")
            if w.shape[-1] not in (hidden, hidden * hc):
                logger.warning(
                    "flex_smooth_quant: {} last dim {} skipped for tied scale of {}",
                    name,
                    w.shape[-1],
                    norm,
                )
                continue
            rows.append(_hidden_rows(w, hidden, hc))
        if not rows:
            logger.warning("flex_smooth_quant: tied group {} has no usable rows; skip", norm)
            return
        merged = torch.cat(rows, dim=0)
        if use_calib:
            raise ValueError(f"{norm}: HC tied calibration requires a model-specific subgraph runner")
        act = _default_act_proxy(merged)
        max_cuda_elems = 512 * 1024**2
        if (
            ctx.device.type == "cuda"
            and merged.numel() + act.numel() <= max_cuda_elems
        ):
            act_s = act.to(ctx.device)
            merged_s = merged.to(ctx.device)
        else:
            act_s, merged_s = act, merged
        if ctx.extras.get("quant_specs") is not None and any(module_spec(ctx, m).bits is not None for m in wide):
            raise ValueError("HC wide-consumer quantization requires a model-specific subgraph runner")
        consumers = [(require_float_weight(weights, weights.weight_key(m), "HC smooth"),
                      module_spec(ctx, m, default_bits=8, default_weight_method="rtn",
                                  use_plan=False)) for m in hidden_mods]
        result = search_scales(act_s, consumers, search_step=search_step,
                               weight_max=compute_weight_channel_max(merged_s, along="in"))
        scales = result.scales
        alpha, beta, mse = result.alpha, result.beta, result.error
        record_search(ctx, norm, result, source="weight_proxy_hc")
        wide_ok = []
        hidden_ok = []
        for name in wide:
            key = weights.weight_key(name)
            w = weights.get(key)
            if w.shape[-1] == hidden * hc:
                wide_ok.append(name)
        for name in hidden_mods:
            key = weights.weight_key(name)
            w = weights.get(key)
            if w.shape[-1] == hidden:
                hidden_ok.append(name)
        absorb_gemma_tied_hc(weights, norm, wide_ok, hidden_ok, scales, hc)
        logger.info(
            "smooth gemma-tied {} wide={} hidden={} alpha={:.2f} beta={:.2f} mse={:.4f}",
            norm,
            len(wide_ok),
            len(hidden_ok),
            alpha,
            beta,
            mse,
        )
