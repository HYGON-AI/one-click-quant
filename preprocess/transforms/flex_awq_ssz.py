"""Activation-aware UpDown scaling evaluated with the deployable quantizer."""

from __future__ import annotations

import torch
from loguru import logger

from preprocess.calib import select_activations
from preprocess.quantization import QuantSpec, module_spec
from preprocess.fused_RTN.rtn import ssz_channelwise
from preprocess.transforms.absorb import (
    absorb_fused_gate_up_down, absorb_up_down, compute_weight_channel_max,
    absorb_mla_ov, absorb_norm_linear, expand_module_globs, match_include,
    module_name_from_weight, require_float_weight, scale_last_dim,
)
from preprocess.transforms.base import PreprocessContext, PreprocessTransform
from preprocess.transforms.subgraph import Subgraph, resolve_subgraphs
from preprocess.transforms.search import record_search, search_scales


@torch.no_grad()
def fake_quant_weight_ssz(weight, step=10, *, bits=4):
    """Compatibility entry for SSZ fake quantisation.

    ``step=1`` historically meant the old RTN compatibility path and remains
    available for older recipes.  New plans use ``QuantSpec(weight_method=
    'ssz')`` and therefore always run the iterative algorithm.
    """
    if step < 1:
        raise ValueError("ssz_step must be positive")
    if int(step) == 1:
        return QuantSpec(bits=bits).weight(weight)
    codes, scale = ssz_channelwise(weight, bits, step=int(step), round_scale_bf16=False)
    return codes.float() * scale


@torch.no_grad()
def search_alpha_awq_ssz(act, down_weight, search_step=0.1, ssz_step=10, weight_bits=4):
    if ssz_step < 1:
        raise ValueError("ssz_step must be positive")
    result = search_scales(act, [(down_weight, QuantSpec(bits=weight_bits,
                                                         weight_method="ssz",
                                                         ssz_step=int(ssz_step)))],
                           search_step=search_step, awq=True,
                           candidate_statistic="abs_max", result_statistic="abs_mean",
                           max_tokens=0)
    return result.alpha, result.error


def _intermediate_act_proxy(weight):
    return compute_weight_channel_max(weight, along="in").unsqueeze(0)


class FlexAwqSszTransform(PreprocessTransform):
    name = "flex_awq_ssz"

    def calibration_targets(self, weights, ctx):
        cfg = ctx.recipe.get(self.name, {})
        kinds = cfg.get("enable_subgraph_type") or ("up-down",)
        targets = set()
        for graph in resolve_subgraphs(weights, ctx, cfg, kinds=kinds):
            if graph.kind == "norm-linear":
                targets.update(
                    s for s in graph.targets
                    if weights.weight_key(s) is not None and ctx.owns_module(s)
                )
            else:
                targets.add(graph.search_target)
        return sorted(targets)

    def apply(self, weights, ctx: PreprocessContext):
        cfg = ctx.recipe.get(self.name, {})
        kinds = cfg.get("enable_subgraph_type") or ("up-down",)
        graphs = resolve_subgraphs(weights, ctx, cfg, kinds=kinds)
        if not graphs:
            logger.warning("flex_awq_ssz: no selected subgraphs")
            return
        for graph in graphs:
            if graph.kind == "up-down":
                self._apply_up_down(weights, ctx, cfg, graph)
            else:
                self._apply_graph(weights, ctx, cfg, graph)

    def _apply_up_down(self, weights, ctx, cfg, graph: Subgraph):
        up, down = graph.source, graph.search_target
        up_key, down_key = weights.weight_key(up), weights.weight_key(down)
        if up_key is None or down_key is None:
            raise ValueError(f"{up}: missing UpDown dependency {down}")
        wu = require_float_weight(weights, up_key, self.name)
        wd = require_float_weight(weights, down_key, self.name)
        if wu.dim() == wd.dim() == 3:
            if wu.shape[1] % 2 or wd.shape != (wu.shape[0], wu.shape[2], wu.shape[1] // 2):
                raise ValueError(f"{up}: incompatible fused gate/up/down layout")
            scales = []
            for expert in range(len(wd)):
                result = self._search(ctx, cfg, down, wd[expert], expert=expert,
                                      num_experts=len(wd), subgraph=graph)
                scales.append(torch.ones(wd.shape[-1]) if result is None else result.scales.cpu())
            absorb_fused_gate_up_down(weights, up, down, torch.stack(scales))
            return
        if wu.dim() != 2 or wd.dim() != 2 or wu.shape[0] != wd.shape[-1]:
            raise ValueError(f"{up}: incompatible UpDown layout")
        result = self._search(ctx, cfg, down, wd, subgraph=graph)
        if result is not None:
            absorb_up_down(weights, up, down, result.scales)

    def _apply_graph(self, weights, ctx, cfg, graph: Subgraph):
        if graph.kind == "norm-linear":
            # A shared EP graph keeps remote consumers in ``targets`` for
            # synchronization, so its first target may not be present on this
            # rank.  Search using the first locally owned weight.
            local_targets = [s for s in graph.targets
                             if weights.weight_key(s) is not None and ctx.owns_module(s)]
            target = local_targets[0] if local_targets else graph.search_target
        else:
            target = graph.search_target
        key = weights.weight_key(target)
        if key is None:
            raise ValueError(f"{graph.kind}: missing target weight {target}")
        if graph.kind == "norm-linear":
            consumers = tuple(s for s in graph.targets
                              if weights.weight_key(s) is not None and ctx.owns_module(s))
        else:
            consumers = (target,)
        weight = require_float_weight(weights, key, self.name)
        result = self._search(ctx, cfg, target, weight, consumers=consumers, subgraph=graph,
                              weights_store=weights)
        if result is None:
            return
        if graph.kind == "norm-linear":
            if not consumers:
                return
            absorb_norm_linear(weights, graph.source, consumers, result.scales,
                               norm_style=ctx.require_adapter().norm_affine())
        elif graph.kind == "linear-linear":
            absorb_up_down(weights, graph.source, target, result.scales)
        elif graph.kind == "ov":
            absorb_mla_ov(weights, graph.source, target, result.scales,
                          heads=int(graph.metadata["heads"]),
                          key_dim=int(graph.metadata["key_dim"]),
                          value_dim=int(graph.metadata["value_dim"]),
                          num_key_value_heads=graph.metadata.get("num_key_value_heads"),
                          group_method=graph.metadata.get("group_method"))
        elif graph.kind == "non-fusion":
            self._absorb_nonfusion(weights, ctx, graph, result.scales)

    def _absorb_nonfusion(self, weights, ctx, graph, scales):
        sink = ctx.extras.get("nonfusion_scale_sink")
        if sink is None:
            raise ValueError(
                "FlexAWQSSZ NonFusion requires ctx.extras['nonfusion_scale_sink']; "
                "a static checkpoint cannot absorb the inverse runtime input scale"
            )
        for target in graph.targets:
            key = weights.weight_key(target)
            if key is None:
                raise ValueError(f"NonFusion target missing: {target}")
            weights.set(key, scale_last_dim(require_float_weight(weights, key, self.name), scales))
        sink(graph, scales.detach().cpu())

    def _search(self, ctx, cfg, down, weight, *, expert=None, num_experts=None,
                consumers=None, subgraph=None, weights_store=None):
        act, source = select_activations(
            ctx, [down], cfg, lambda: _intermediate_act_proxy(weight),
            expert=expert, num_experts=num_experts,
        )
        if act is None:
            record_search(ctx, down, None, source=source, expert=expert)
            return None
        default_method = cfg.get("weight_method")
        if default_method is None:
            default_method = "ssz" if "ssz_step" in cfg and int(cfg["ssz_step"]) > 1 else "rtn"
        if consumers is None:
            consumers = (down,)
        consumer_specs = []
        for module in consumers:
            if module == down and len(consumers) == 1:
                consumer_weight = weight
            else:
                if weights_store is None:
                    raise ValueError("multi-consumer AWQ search requires a WeightStore")
                consumer_weight = require_float_weight(
                    weights_store, weights_store.weight_key(module), self.name
                )
            consumer_specs.append((consumer_weight, module_spec(
                ctx,
                module,
                default_bits=int(cfg.get("weight_bits", 4)),
                default_weight_method=str(default_method).lower(),
                default_ssz_step=int(cfg.get("ssz_step", 10)),
            )))
        reference_awq = getattr(ctx.adapter, "awq_use_scale_statistic", False)
        default_statistic = "abs_mean" if reference_awq else "abs_max"
        final_statistic = cfg.get("scale_statistic", cfg.get("act_statistic", default_statistic))
        cached_stat = ctx.extras.get("activation_statistic")
        if reference_awq and "search_statistic" not in cfg:
            # The reference searches on the full calibration statistic, even
            # when only a subset of tokens is retained for scoring.
            statistics = dict(statistic=final_statistic, act_max=cached_stat)
        else:
            statistics = dict(candidate_statistic=cfg.get("search_statistic", "abs_max"),
                              result_statistic=final_statistic, result_act_max=cached_stat)
        result = search_scales(
            act.to(ctx.device),
            consumer_specs,
            awq=True, search_step=float(cfg.get("search_step", 0.1)),
            keep_first_minimum=getattr(ctx.adapter, "keep_first_search_minimum", False),
            max_tokens=cfg.get("max_search_tokens", 2048), alpha=cfg.get("alpha"),
            **statistics,
        )
        details = dict(source=source, expert=expert, tokens=act.shape[0])
        kind = getattr(subgraph, "kind", "up-down")
        if not reference_awq or kind != "up-down":
            details["subgraph"] = kind
        record_search(ctx, down, result, **details)
        logger.info("AWQ {} alpha={:.2f} error={:.6f} baseline={:.6f}",
                    down, result.alpha, result.error, result.baseline)
        return result
