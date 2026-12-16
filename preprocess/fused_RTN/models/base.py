"""Hooks through which model policies customize the shared fused pipeline.

Checkpoint loading adapters can inherit this class to add fused-specific
behavior. Existing MoE-Quant adapters use its conservative defaults unchanged.
"""

from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple


class FusedModelPolicy:
    """Default policy: no extra targets and no split across transform dependencies."""

    additional_quantizable_leaves = frozenset()
    additional_quantizable_leaf_patterns = ()
    supported_recipe_options = frozenset({"flex_on_globals"})

    def configure_fused_recipe(
        self, recipe: Dict[str, Any], *, bits: int, activation_bits: int,
        pack_format: str, weight_dtype: str,
    ) -> None:
        """Validate generic options; model subclasses interpret their own options."""
        options = recipe.get("fused") or {}
        if not isinstance(options, dict):
            raise ValueError("recipe.fused must be a mapping")
        unknown = set(options) - self.supported_recipe_options
        if unknown:
            raise ValueError(f"Model policy does not support fused options: {sorted(unknown)}")

    def manifest_metadata(self) -> Dict[str, Any]:
        """Additional model-specific metadata for dry-run and output manifests."""
        return {}

    def split_preprocess_keys(
        self, keys: Sequence[str], recipe: Dict[str, Any],
        transform_names: Sequence[str], *, preprocess_adapter_name: str,
    ) -> Tuple[List[str], List[str]]:
        """Return (dependent keys, safe passthrough keys); default keeps all together."""
        return list(keys), []


def get_fused_policy(checkpoint_adapter: Any) -> FusedModelPolicy:
    """Reuse a local policy or supply safe defaults for existing loading adapters."""
    if isinstance(checkpoint_adapter, FusedModelPolicy):
        return checkpoint_adapter
    return FusedModelPolicy()
