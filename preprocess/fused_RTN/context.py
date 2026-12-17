"""Preprocess context with EP / layer ownership for fused layer transforms.

Adapted from ``preprocess/fused_MOEQuant/fused_ctx.py``. Two differences:

* ownership is resolved through :class:`fused_RTN.naming.LayerNaming` instead
  of the ``\\.layers\\.(\\d+)\\.`` regex (``mtp.layers.0`` must *not* look like
  decoder block 0);
* ``owned_layers`` lets a "layer-parallel" model adapter (Qwen3.8 fused
  experts) claim whole blocks while an "expert-parallel" adapter (Kimi) claims
  routed-expert slices.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Set, Tuple

import torch

from preprocess.fused_RTN.naming import LayerNaming
from preprocess.fused_RTN.stores import parse_expert_id
from preprocess.transforms.base import PreprocessContext


@dataclass
class FusedPreprocessContext(PreprocessContext):
    """Like ``PreprocessContext``, but ``owns_module`` uses the EP / layer split.

    Shared (non-expert) modules: every rank owns them (each applies the same
    deterministic weight-side transform).
    Routed experts: only ``expert_start <= id < expert_end``.
    Decoder blocks: only those in ``owned_layers`` (layer-parallel mode).
    Non-layer names: rank0 only (embed / lm_head / MTP job-level rotates).
    """

    expert_start: int = 0
    expert_end: int = 10**9
    active_layer: Optional[int] = None
    naming: Optional[LayerNaming] = None
    owned_layers: Optional[Set[int]] = None
    globals_bucket: bool = False

    def owns_module(self, name: str) -> bool:
        lid = self.layer_of(name)
        if self.active_layer is not None and lid is not None and lid != self.active_layer:
            return False
        if lid is None:
            if self.globals_bucket:
                return self.rank == 0
            return self.rank == 0
        if self.owned_layers is not None and lid not in self.owned_layers:
            return False
        eid = parse_expert_id(name)
        if eid is not None:
            return self.expert_start <= eid < self.expert_end
        return True

    def layer_of(self, name: str) -> Optional[int]:
        if self.naming is None:
            return None
        return self.naming.layer_of(name)


def make_fused_ctx(
    *,
    model_dir: str,
    config: Dict[str, Any],
    recipe: Dict[str, Any],
    device: Any,
    pp_adapter: Any,
    rank: int,
    world_size: int,
    expert_range: Tuple[int, int],
    active_layer: Optional[int] = None,
    layer_ids: Optional[Set[int]] = None,
    naming: Optional[LayerNaming] = None,
    owned_layers: Optional[Set[int]] = None,
    globals_bucket: bool = False,
    act_stats: Optional[Dict[str, torch.Tensor]] = None,
) -> FusedPreprocessContext:
    start, end = expert_range
    if not isinstance(device, torch.device):
        device = torch.device(device)
    return FusedPreprocessContext(
        model_dir=model_dir,
        config=config,
        recipe=recipe,
        device=device,
        adapter=pp_adapter,
        act_stats=act_stats if act_stats is not None else {},
        extras={},
        layer_ids=layer_ids,
        rank=rank,
        world_size=world_size,
        expert_start=start,
        expert_end=end,
        active_layer=active_layer,
        naming=naming,
        owned_layers=owned_layers,
        globals_bucket=globals_bucket,
    )
