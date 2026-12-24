"""Per-layer flex_* scheduling (never whole-model QuaRotTransform).

Copied from ``preprocess/fused_MOEQuant/layer_transforms.py``.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from preprocess.transforms import TRANSFORM_REGISTRY
from preprocess.transforms.base import PreprocessContext

logger = logging.getLogger(__name__)


def apply_layer_flex(
    weights: Any,
    ctx: PreprocessContext,
    recipe: Dict[str, Any],
    *,
    transform_names: Optional[List[str]] = None,
) -> None:
    """Run flex transforms in recipe order against the current-layer weight store."""
    if transform_names is None:
        from preprocess.fused_RTN.recipe import flex_transform_names

        transform_names = flex_transform_names(recipe)
    for name in transform_names:
        ctx.extras["current_transform"] = name
        cls = TRANSFORM_REGISTRY.get(name)
        if cls is None:
            raise KeyError(f"Unknown flex transform {name!r} for fused layer pass")
        logger.info(
            "layer_transforms: applying %s (layer=%s rank=%s)",
            name,
            getattr(ctx, "active_layer", None),
            ctx.rank,
        )
        cls().apply(weights, ctx)
        ctx.extras.setdefault("applied_transforms", []).append(name)
