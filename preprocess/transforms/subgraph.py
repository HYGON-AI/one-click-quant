# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Common subgraph descriptions for Flex AWQ-SSZ and Flex SmoothQuant.

The two transforms used to rediscover the same dependency graph independently.
Keeping the graph in one small, model-agnostic representation makes calibration
targets, search consumers and absorption use the same set of modules.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, List, Sequence

from preprocess.transforms.absorb import (
    expand_module_globs,
    match_include,
    module_name_from_weight,
)


@dataclass(frozen=True)
class Subgraph:
    """A quantization subgraph.

    ``source`` is the module whose output is rescaled (Norm or upstream
    Linear). ``targets`` are the modules consuming the rescaled channels.
    NonFusion has no absorbable source and therefore requires a runtime scale
    hook; its scale is recorded in the context by the transform.
    """

    kind: str
    source: str | None
    targets: tuple[str, ...]
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        object.__setattr__(self, "kind", str(self.kind).lower())
        object.__setattr__(self, "source", None if self.source is None else str(self.source))
        object.__setattr__(self, "targets", tuple(str(target) for target in self.targets))
        object.__setattr__(self, "metadata", dict(self.metadata or {}))

    @property
    def modules(self) -> tuple[str, ...]:
        return tuple(x for x in ((self.source,) if self.source else ()) + self.targets if x)

    @property
    def search_target(self) -> str:
        if not self.targets:
            raise ValueError(f"{self.kind} subgraph has no target")
        return self.targets[0]

    def matches(self, patterns: Sequence[str]) -> bool:
        return any(match_include(name, patterns) for name in self.modules)


# Named aliases keep the public API readable for callers that want to dispatch
# by type while the transforms still share one immutable data contract.
NormLinearSubgraph = Subgraph
LinearLinearSubgraph = Subgraph
UpDownSubgraph = Subgraph
OVSubgraph = Subgraph
NonFusionSubgraph = Subgraph


def _allowed(name: str, include: Sequence[str], exclude: Sequence[str]) -> bool:
    return (not include or match_include(name, include)) and not match_include(name, exclude)


def _append_unique(out: List[Subgraph], seen: set[tuple], graph: Subgraph) -> None:
    key = (graph.kind, graph.source, graph.targets)
    if key not in seen:
        seen.add(key)
        out.append(graph)


def resolve_subgraphs(weights, ctx, cfg: dict[str, Any], *, kinds: Iterable[str] | None = None) -> List[Subgraph]:
    """Resolve all adapter-declared subgraphs selected by a recipe.

    ``nonfusion_include`` is intentionally separate from ``include``. A static
    checkpoint cannot preserve a NonFusion scale without a runtime hook, so a
    caller must opt into that explicit contract instead of accidentally making
    every ordinary seed a non-fusion group.
    """

    adapter = ctx.require_adapter()
    raw_enabled = kinds if kinds is not None else cfg.get("enable_subgraph_type")
    if raw_enabled is None:
        raw_enabled = ("norm-linear", "linear-linear")
    if isinstance(raw_enabled, str):
        raw_enabled = (raw_enabled,)
    enabled = {str(kind).lower() for kind in raw_enabled}
    include_raw = cfg.get("include") or []
    exclude_raw = cfg.get("exclude") or []
    include = [include_raw] if isinstance(include_raw, str) else list(include_raw)
    exclude = [exclude_raw] if isinstance(exclude_raw, str) else list(exclude_raw)
    out: List[Subgraph] = []
    seen: set[tuple] = set()

    if "norm-linear" in enabled:
        # SmoothQuant may intentionally expose more groups than QuaRot can
        # fuse (for example Qwen hyper-connection norms).  Adapters can
        # override ``build_norm_linear_map`` while retaining the stricter
        # ``build_ln_fuse_map`` for rotation.
        norm_builder = getattr(adapter, "build_norm_linear_map", None)
        if norm_builder is None:
            norm_builder = adapter.build_ln_fuse_map
        for norm, consumers in norm_builder(ctx.text_config).items():
            all_consumers = tuple(consumers)
            local_present = tuple(c for c in all_consumers if weights.weight_key(c) is not None)
            if not local_present or not ctx.owns_module(norm):
                continue
            if not (_allowed(norm, include, exclude) or any(_allowed(c, include, exclude) for c in all_consumers)):
                continue
            # Keep the complete adapter consumer list.  EP ranks need the
            # remote names to detect a shared Norm and synchronize statistics;
            # the transform filters the local weights before mutation.
            _append_unique(out, seen, Subgraph("norm-linear", norm, all_consumers))

    if "linear-linear" in enabled:
        for source, target in adapter.build_linear_pairs(ctx.text_config):
            if not ctx.owns_module(source) or not ctx.owns_module(target):
                continue
            if not (_allowed(source, include, exclude) or _allowed(target, include, exclude)):
                continue
            if weights.weight_key(source) is None or weights.weight_key(target) is None:
                continue
            _append_unique(out, seen, Subgraph("linear-linear", source, (target,)))

    if "up-down" in enabled:
        for key in expand_module_globs(weights, include):
            source = module_name_from_weight(key)
            target = adapter.resolve_up_down(source)
            if target is None or not ctx.owns_module(source):
                continue
            if match_include(source, exclude) or match_include(target, exclude):
                continue
            if weights.weight_key(target) is None:
                continue
            _append_unique(out, seen, Subgraph("up-down", source, (target,)))

    if "ov" in enabled:
        for pair in adapter.build_ov_pairs(ctx.text_config):
            source, target = pair["source"], pair["target"]
            if not ctx.owns_module(source) or not ctx.owns_module(target):
                continue
            if not (_allowed(source, include, exclude) or _allowed(target, include, exclude)):
                continue
            if weights.weight_key(source) is None or weights.weight_key(target) is None:
                continue
            _append_unique(out, seen, Subgraph("ov", source, (target,), dict(pair)))

        # An explicitly selected OV pair replaces the KV norm edge. Otherwise
        # the same projection would participate in two Smooth compensations.
        ov_sources = {graph.source for graph in out if graph.kind == "ov"}
        out = [graph for graph in out if not (
            graph.kind == "norm-linear" and len(graph.targets) == 1 and graph.targets[0] in ov_sources
        )]

    if "non-fusion" in enabled or "nonfusion" in enabled:
        patterns_raw = cfg.get("nonfusion_include") or []
        patterns = [patterns_raw] if isinstance(patterns_raw, str) else list(patterns_raw)
        for key in expand_module_globs(weights, patterns):
            target = module_name_from_weight(key)
            if not ctx.owns_module(target) or match_include(target, exclude):
                continue
            _append_unique(out, seen, Subgraph("non-fusion", None, (target,),
                                               {"runtime_hook": cfg.get("nonfusion_runtime_hook")}))

    return out


__all__ = [
    "Subgraph", "NormLinearSubgraph", "LinearLinearSubgraph",
    "UpDownSubgraph", "OVSubgraph", "NonFusionSubgraph", "resolve_subgraphs",
]
