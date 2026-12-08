"""Bootstrap ``utils/MoE-Quant`` onto ``sys.path`` without editing that tree.

Copied from ``preprocess/fused_MOEQuant/moe_quant_path.py`` (no import from it).
The MoE-Quant tree is the shared quantization *library*: this package only uses
its checkpoint-naming adapters and ``loading_utils`` materialize helpers.
"""

from __future__ import annotations

import sys
from pathlib import Path

_MOE_QUANT_ROOT: Path | None = None


def moe_quant_root() -> Path:
    global _MOE_QUANT_ROOT
    if _MOE_QUANT_ROOT is None:
        # preprocess/fused_RTN/ -> one-click-quant/
        ocq = Path(__file__).resolve().parents[2]
        root = ocq / "utils" / "MoE-Quant"
        if not (root / "quant.py").is_file():
            raise FileNotFoundError(
                f"MoE-Quant not found at {root}. Expected utils/MoE-Quant/quant.py "
                "under one-click-quant."
            )
        _MOE_QUANT_ROOT = root
    return _MOE_QUANT_ROOT


def ensure_moe_quant_on_path() -> Path:
    """Insert MoE-Quant root so ``import src`` / ``import pack_quantized_model`` work."""
    root = moe_quant_root()
    s = str(root)
    if s not in sys.path:
        sys.path.insert(0, s)
    return root
