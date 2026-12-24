"""Per-model adapter interface (rotate / LN map / subgraph resolution).

Transforms are model-agnostic; architecture-specific names live here
(per-model architecture glue for preprocess).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple


class ModelAdapter(ABC):
    """Architecture glue for preprocess.

    Required for QuaRot (LN fuse + rotate pairs) and for resolving
    NormLinear / UpDown subgraphs when Flex transforms run.
    """

    name: str = "base"

    @abstractmethod
    def build_ln_fuse_map(
        self,
        cfg: Dict[str, Any],
        num_layers: Optional[int] = None,
    ) -> Dict[str, List[str]]:
        """``norm_module -> [linear_module, ...]`` (no ``.weight`` suffix).

        Also the source of truth for Flex Smooth NormLinear completeness:
        every listed Linear must be scaled together with the Norm.
        """

    def build_norm_linear_map(
        self,
        cfg: Dict[str, Any],
        num_layers: Optional[int] = None,
    ) -> Dict[str, List[str]]:
        """Return the NormLinear groups used by Flex SmoothQuant.

        QuaRot and SmoothQuant sometimes have different legal fusion maps.  A
        model adapter can override this method when a norm feeds an
        elementwise or hyper connection that must remain unfused for QuaRot
        but still participates in Smooth search.  The default preserves the
        historical LN fuse map.
        """
        return self.build_ln_fuse_map(cfg, num_layers=num_layers)

    @abstractmethod
    def build_rotate_pairs(
        self,
        cfg: Dict[str, Any],
        *,
        block_size: int = 32,
        num_layers: Optional[int] = None,
        num_experts: Optional[int] = None,
    ) -> Tuple[List[Tuple[Dict[str, str], Dict[str, str]]], Dict[str, Any]]:
        """Return ``([(left_map, right_map), ...], rot_meta)``.

        Each map is ``module_name -> rot_key``; ``rot_meta[rot_key]`` describes
        how to build that rotation matrix (size / mode / block_size).
        """

    def resolve_up_down(self, up_module: str) -> Optional[str]:
        """Map an UpDown seed (e.g. ``...w3`` / ``...up_proj``) to its down partner.

        Return ``None`` if ``up_module`` is not an up-projection for this model.
        """
        return None

    def build_linear_pairs(self, cfg: Dict[str, Any]) -> List[Tuple[str, str]]:
        """Consecutive linears with exactly one reader and no intervening nonlinearity."""
        return []

    def build_ov_pairs(self, cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
        """MLA KV→O pairs with explicit per-head key/value dimensions."""
        return []

    def resolve_norm_linear(
        self,
        seed_module: str,
        cfg: Dict[str, Any],
        *,
        num_layers: Optional[int] = None,
    ) -> Optional[Tuple[str, List[str]]]:
        """Resolve ``(norm, all_linear_consumers)`` for a Flex Smooth seed.

        Default: look up ``build_norm_linear_map`` (seed may be a Norm or any
        consumer). Override only when the adapter needs custom seed logic.
        """
        ln_map = self.build_norm_linear_map(cfg, num_layers=num_layers)
        if seed_module in ln_map:
            return seed_module, list(ln_map[seed_module])
        for norm, consumers in ln_map.items():
            if seed_module in consumers:
                return norm, list(consumers)
        return None

    def prepare_weights(self, weights: Any, ctx: Any) -> None:
        """Optional hook before transforms (e.g. MXFP4→BF16 unpack).

        Default: no-op. the Kimi adapter unpacks ``weight_packed`` experts.
        """
        return

    def norm_affine(self) -> str:
        """``rms`` (gamma init ones, Smooth does ``gamma /= s``) or ``gemma`` (``1+gamma``)."""
        return "rms"

    def hidden_smooth_partners(self, norm_module: str, cfg: Dict[str, Any]) -> List[str]:
        """Extra hidden-size linears that must share a tied hyper-connection Smooth scale.

        Used when a Gemma norm of size ``hc_count * hidden`` feeds both wide
        (10240-d) linears and the mean-mixed hidden consumers. Default: none.
        """
        return []
