"""Read-only view of a HuggingFace safetensors checkpoint directory.

Copied from ``preprocess/fused_MOEQuant/provider.py`` (``SafetensorsSource``
only; the overlay/scratch scaffolding is not used by this entry because one
layer is materialised per rank instead of overlaid on a live model).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, Iterable, List

from safetensors import safe_open


def _build_weight_map_from_safetensors_files(model_dir: Path) -> Dict[str, str]:
    """Fallback for unindexed ``*.safetensors`` dirs (aligned with MoE-Quant)."""
    weight_map: Dict[str, str] = {}
    files = sorted(name for name in os.listdir(model_dir) if name.endswith(".safetensors"))
    if not files:
        raise FileNotFoundError(f"Cannot find any *.safetensors under {model_dir}")
    for weight_path in files:
        with safe_open(model_dir / weight_path, framework="pt", device="cpu") as f:
            for key in f.keys():
                weight_map[key] = weight_path
    return weight_map


class SafetensorsSource:
    """Read-only view of a HuggingFace safetensors checkpoint directory."""

    def __init__(self, model_dir: str | Path):
        self.model_dir = Path(model_dir)

    def load_index(self) -> Dict[str, str]:
        index_path = self.model_dir / "model.safetensors.index.json"
        if not index_path.is_file():
            alts = sorted(self.model_dir.glob("*.safetensors.index.json"))
            index_path = alts[0] if alts else index_path
        single = self.model_dir / "model.safetensors"
        if index_path.is_file():
            idx = json.loads(index_path.read_text(encoding="utf-8"))
            weight_map = dict(idx.get("weight_map", {}))
            if not weight_map:
                raise ValueError(f"Invalid safetensors index (empty weight_map): {index_path}")
        elif single.is_file():
            with safe_open(single, framework="pt", device="cpu") as f:
                keys = list(f.keys())
            weight_map = {k: "model.safetensors" for k in keys}
        else:
            weight_map = _build_weight_map_from_safetensors_files(self.model_dir)
        self.weight_map = weight_map
        return weight_map

    def names(self) -> List[str]:
        return list(self.weight_map.keys())

    def has(self, key: str) -> bool:
        return key in self.weight_map

    def keys_with_prefix(self, prefix: str) -> List[str]:
        return [k for k in self.weight_map if k.startswith(prefix)]

    def filter_keys(self, keys: Iterable[str]) -> List[str]:
        want = set(keys)
        return [k for k in self.weight_map if k in want]
