"""Layer-wise QuaRot for the fused RTN entry (global R, per-layer apply).

Copied from ``preprocess/fused_MOEQuant/layer_quarot.py``. Must never call
``QuaRotTransform.apply`` (whole-model scan): the fused entry holds exactly one
decoder layer in memory per rank. Reuses the shared transform helpers
``_apply_one`` / ``_fuse_layernorms`` / ``_build_rot_tensors``.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import torch

from preprocess.transforms.base import PreprocessContext, module_layer_id
from preprocess.transforms.quarot import QuaRotTransform

logger = logging.getLogger(__name__)


class LayerQuaRotSession:
    """Build global rotation matrices once; apply LN-fuse + rotate per layer."""

    def __init__(
        self,
        *,
        pp_adapter: Any,
        text_config: dict,
        recipe: dict,
        device: torch.device,
        rank: int = 0,
        world_size: int = 1,
    ):
        self.pp_adapter = pp_adapter
        self.text_config = text_config
        self.recipe = recipe
        self.device = device
        self.rank = rank
        self.world_size = world_size

        qcfg = recipe.get("quarot") or {}
        self.block_size = int(qcfg.get("block_size", 32))
        self.seed = int(qcfg.get("seed", 1234))
        self.fuse_ln = bool(qcfg.get("fuse_ln", True))
        self.local_only = bool(qcfg.get("local_only", False))
        if self.local_only:
            self.fuse_ln = False
        if qcfg.get("max_layers") is not None or qcfg.get("max_experts") is not None:
            raise ValueError(
                "LayerQuaRotSession: quarot.max_layers/max_experts are not supported "
                "under fused_RTN (would desync from the full-model pack)."
            )

        num_layers = int(text_config["num_hidden_layers"])
        num_experts = int(text_config.get("num_experts") or 0)
        self.num_layers = num_layers
        self.num_experts = num_experts

        self._helper = QuaRotTransform()
        if self.local_only:
            if not pp_adapter.build_linear_pairs(text_config):
                raise ValueError("local QuaRot requires adapter-proven consecutive linear pairs")
            pairs, meta = [], {}
        else:
            pairs, meta = pp_adapter.build_rotate_pairs(
                text_config, block_size=self.block_size,
                num_layers=num_layers, num_experts=num_experts or None,
            )
        self.rot_meta = meta
        self.pairs: List[Tuple[Dict[str, str], Dict[str, str]]] = pairs
        rots = self._helper._build_rot_tensors(meta, seed=self.seed, cfg=text_config)
        compute = (
            device
            if isinstance(device, torch.device) and device.type == "cuda"
            else torch.device("cpu")
        )
        self.rots_compute = {k: v.to(compute) for k, v in rots.items()}
        self.compute_device = compute
        self._rots_cpu = {k: v.cpu() for k, v in rots.items()}
        logger.info(
            "layer_quarot: job R built seed=%s block_size=%s layers=%s experts=%s "
            "device=%s rank=%s/%s",
            self.seed,
            self.block_size,
            num_layers,
            num_experts,
            compute,
            rank,
            world_size,
        )

    # -- per layer -----------------------------------------------------------
    def apply_layer(self, weights: Any, ctx: PreprocessContext, block_idx: int) -> int:
        """LN-fuse + rotate modules belonging to ``block_idx`` (EP-filtered)."""
        if block_idx >= self.num_layers:
            return 0
        if self.local_only:
            return self._helper.apply_local_pairs(weights, ctx)
        if self.fuse_ln:
            self._fuse_layer_norms(weights, ctx, block_idx)

        applied = 0
        for left_map, right_map in self.pairs:
            for mod, rot_key in right_map.items():
                if module_layer_id(mod) != block_idx:
                    continue
                if not ctx.owns_module(mod):
                    continue
                if weights.weight_key(mod) is None:
                    continue
                if rot_key not in self.rots_compute:
                    continue
                applied += int(
                    self._helper._apply_one(
                        weights,
                        mod,
                        self.rots_compute[rot_key],
                        right=True,
                        device=self.compute_device,
                        block_size=self._helper._block_size(self.rot_meta, rot_key),
                    )
                )
            for mod, rot_key in left_map.items():
                if module_layer_id(mod) != block_idx:
                    continue
                if not ctx.owns_module(mod):
                    continue
                if weights.weight_key(mod) is None:
                    continue
                if rot_key not in self.rots_compute:
                    continue
                applied += int(
                    self._helper._apply_one(
                        weights,
                        mod,
                        self.rots_compute[rot_key],
                        right=False,
                        device=self.compute_device,
                        block_size=self._helper._block_size(self.rot_meta, rot_key),
                    )
                )
        logger.info(
            "layer_quarot: layer=%s applied=%s rank=%s", block_idx, applied, self.rank
        )
        return applied

    # -- job-level (non-layer) ----------------------------------------------
    def apply_non_layer(self, weights: Any, ctx: PreprocessContext) -> int:
        """Rotate embed / lm_head / projector (no ``layers.N`` in name)."""
        applied = 0
        for left_map, right_map in self.pairs:
            for mod, rot_key in right_map.items():
                if module_layer_id(mod) is not None:
                    continue
                if not ctx.owns_module(mod):
                    continue
                if weights.weight_key(mod) is None:
                    continue
                if rot_key not in self.rots_compute:
                    continue
                applied += int(
                    self._helper._apply_one(
                        weights,
                        mod,
                        self.rots_compute[rot_key],
                        right=True,
                        device=self.compute_device,
                    )
                )
            for mod, rot_key in left_map.items():
                if module_layer_id(mod) is not None:
                    continue
                if not ctx.owns_module(mod):
                    continue
                if weights.weight_key(mod) is None:
                    continue
                if rot_key not in self.rots_compute:
                    continue
                applied += int(
                    self._helper._apply_one(
                        weights,
                        mod,
                        self.rots_compute[rot_key],
                        right=False,
                        device=self.compute_device,
                    )
                )
        logger.info("layer_quarot: non-layer applied=%s rank=%s", applied, self.rank)
        return applied

    def rotate_weight_tensor(
        self,
        module: str,
        weight: torch.Tensor,
        *,
        right: Optional[bool] = None,
    ) -> torch.Tensor:
        """Rotate a standalone tensor with the job-global R.

        Applies **all** matching pairs (right then left within each pair). Used
        when an unquantised global tensor is materialised late.
        """
        from preprocess.transforms.hadamard import rotate_weight

        out = weight
        for left_map, right_map in self.pairs:
            if right is not False and module in right_map:
                rot_key = right_map[module]
                if rot_key in self._rots_cpu:
                    out = rotate_weight(
                        out,
                        self._rots_cpu[rot_key],
                        right_rotate=True,
                        device=torch.device("cpu"),
                    )
            if right is not True and module in left_map:
                rot_key = left_map[module]
                if rot_key in self._rots_cpu:
                    out = rotate_weight(
                        out,
                        self._rots_cpu[rot_key],
                        right_rotate=False,
                        device=torch.device("cpu"),
                    )
        return out

    def fuse_non_layer_norms(self, weights: Any, ctx: PreprocessContext) -> None:
        """Fuse final ``model.norm`` -> ``lm_head`` (and similar non-layer LN maps)."""
        if not self.fuse_ln:
            return
        ln_map = self.pp_adapter.build_ln_fuse_map(self.text_config, self.num_layers)
        filtered = {
            ln: [c for c in consumers if module_layer_id(c) is None]
            for ln, consumers in ln_map.items()
            if module_layer_id(ln) is None
        }
        filtered = {ln: cons for ln, cons in filtered.items() if cons}
        if not filtered:
            return
        self._run_fuse(weights, ctx, filtered)
        logger.info(
            "layer_quarot: non-layer LN fuse targets=%s rank=%s",
            list(filtered),
            self.rank,
        )

    def apply_job_non_layer(self, weights: Any, ctx: PreprocessContext) -> int:
        """Job-start: final-norm fuse + rotate embed/lm_head/projector."""
        self.fuse_non_layer_norms(weights, ctx)
        return self.apply_non_layer(weights, ctx)

    # -- internals -----------------------------------------------------------
    def _fuse_layer_norms(
        self, weights: Any, ctx: PreprocessContext, block_idx: int
    ) -> None:
        ln_map = self.pp_adapter.build_ln_fuse_map(self.text_config, self.num_layers)
        filtered: Dict[str, List[str]] = {}
        for ln_mod, linears in ln_map.items():
            if module_layer_id(ln_mod) != block_idx:
                cons = [x for x in linears if module_layer_id(x) == block_idx]
                if not cons and module_layer_id(ln_mod) is not None:
                    continue
                if cons:
                    filtered[ln_mod] = cons
                continue
            filtered[ln_mod] = [
                x for x in linears if module_layer_id(x) in (None, block_idx)
            ]
        if not filtered:
            return
        self._run_fuse(weights, ctx, filtered)

    def _run_fuse(
        self, weights: Any, ctx: PreprocessContext, filtered: Dict[str, List[str]]
    ) -> None:
        orig_build = self.pp_adapter.build_ln_fuse_map

        def _filtered_map(cfg, num_layers=None):
            return filtered

        self.pp_adapter.build_ln_fuse_map = _filtered_map  # type: ignore[method-assign]
        try:
            self._helper._fuse_layernorms(
                weights, self.pp_adapter, self.text_config, self.num_layers, ctx
            )
        finally:
            self.pp_adapter.build_ln_fuse_map = orig_build  # type: ignore[method-assign]


def assert_not_whole_model_quarot(fn) -> None:
    """Guard: whole-model ``QuaRotTransform.apply`` must not run under fused."""
    if getattr(fn, "__qualname__", "").endswith("QuaRotTransform.apply"):
        raise RuntimeError(
            "fused_RTN must not call whole-model QuaRotTransform.apply; "
            "use layer_quarot.LayerQuaRotSession"
        )
