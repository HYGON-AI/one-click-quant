"""Weight stores used by the fused RTN layer pass.

``DeviceWeightStore`` keeps one layer's tensors on the compute device and lets
the shared ``preprocess.transforms`` mutate them in place through the standard
``get/set/has/weight_key/names/maybe_spill`` surface.

Derived from ``preprocess/fused_MOEQuant/module_store.py`` but reduced to what
this pipeline needs (no live ``nn.Parameter`` view, no scratch spill: exactly
one layer is resident per rank, so EP + layer-end release is sufficient).
"""

from __future__ import annotations

import logging
import re
from typing import Dict, Iterable, List, Optional

import torch

logger = logging.getLogger(__name__)

_EXPERT_RE = re.compile(r"\.experts\.(\d+)\.")


def _nbytes(t: torch.Tensor) -> int:
    return int(t.numel() * t.element_size())


def parse_expert_id(name: str) -> Optional[int]:
    m = _EXPERT_RE.search(name)
    return int(m.group(1)) if m else None


def module_name_from_key(key: str) -> str:
    if key.endswith(".weight") or key.endswith(".bias"):
        return key.rsplit(".", 1)[0]
    return key


class DeviceWeightStore:
    """One layer's ``{checkpoint_key: tensor}`` on a single compute device.

    ``set`` takes ownership of the incoming tensor (no clone): transforms
    allocate a fresh result and drop the old one, which keeps peak host/device
    memory at ~one extra tensor instead of two.
    """

    def __init__(
        self,
        tensors: Dict[str, torch.Tensor],
        device: str | torch.device = "cpu",
    ):
        self.device = torch.device(device)
        self._tensors: Dict[str, torch.Tensor] = {}
        for key, tensor in tensors.items():
            t = tensor.detach()
            if t.device != self.device:
                t = t.to(self.device)
            self._tensors[key] = t.contiguous() if not t.is_contiguous() else t
        self.dirty: set[str] = set()

    # -- WeightStore surface -------------------------------------------------
    def names(self) -> List[str]:
        return list(self._tensors.keys())

    def has(self, key: str) -> bool:
        return key in self._tensors

    def weight_key(self, module: str) -> Optional[str]:
        wk = f"{module}.weight"
        if wk in self._tensors:
            return wk
        if module in self._tensors:
            return module
        return None

    def get(
        self, key: str, device: str | torch.device | None = None
    ) -> torch.Tensor:
        if key not in self._tensors:
            raise KeyError(key)
        t = self._tensors[key]
        if device is None:
            return t
        target = torch.device(device)
        if target != t.device:
            return t.to(target)
        return t

    def set(self, key: str, tensor: torch.Tensor) -> None:
        if key not in self._tensors:
            raise KeyError(f"DeviceWeightStore: unknown key {key}")
        dest = self._tensors[key]
        src = tensor.detach()
        if tuple(src.shape) != tuple(dest.shape):
            raise ValueError(
                f"DeviceWeightStore.set shape mismatch for {key}: "
                f"{tuple(src.shape)} vs {tuple(dest.shape)}"
            )
        if src.device != self.device:
            src = src.to(self.device)
        if not src.is_contiguous():
            src = src.contiguous()
        self._tensors[key] = src
        self.dirty.add(key)

    def maybe_spill(self, *, force: bool = False) -> int:  # API compatibility
        return 0

    # -- helpers -------------------------------------------------------------
    def subset(self, keys: Iterable[str]) -> Dict[str, torch.Tensor]:
        out: Dict[str, torch.Tensor] = {}
        for key in keys:
            if key in self._tensors:
                out[key] = self._tensors[key]
        return out

    def pop(self, key: str) -> Optional[torch.Tensor]:
        """Release one tensor (after it has been packed)."""
        self.dirty.discard(key)
        return self._tensors.pop(key, None)

    def total_bytes(self) -> int:
        return sum(_nbytes(t) for t in self._tensors.values())

    def __len__(self) -> int:
        return len(self._tensors)
