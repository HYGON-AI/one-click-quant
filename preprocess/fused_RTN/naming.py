"""Checkpoint naming -> layer bucket resolution.

Every pipeline stage needs to know which decoder block a tensor belongs to
(per-layer materialisation, EP / layer ownership, per-layer transforms). The
original code used ``module_layer_id``'s ``\\.layers\\.(\\d+)\\.`` regex, which is
wrong for checkpoints that carry *more* than one ``layers.N`` namespace:

* Qwen3.8-Flash-Next keeps the MTP head at ``mtp.layers.0.*``: the regex maps
  it onto decoder block 0, so MTP tensors were treated as layer-0 tensors and
  never written at all.

Resolution here is prefix-based instead: the model adapter publishes one prefix
per decoder block (``get_layer_prefix(i)``) and a name belongs to the block
whose prefix it starts with. Anything else is a "global" (non-layer) tensor.

``Qwen38FlashNextCheckpointAdapter``-style adapters may additionally expose a
``layer_prefix`` override, but the generic form (adapter ``get_layer_prefix``)
covers every model fused_RTN supports.
"""

from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

__all__ = ["LayerNaming", "GLOBAL_BUCKET"]

#: Bucket key for tensors that do not belong to a decoder block.
GLOBAL_BUCKET: Optional[int] = None

_LAYER_RE = re.compile(r"\.layers\.(\d+)\.")


class LayerNaming:
    """Map a checkpoint tensor name onto a decoder-block index (or ``None``)."""

    def __init__(self, prefixes: Sequence[str]):
        self.prefixes: Tuple[str, ...] = tuple(str(p) for p in prefixes)
        if not self.prefixes:
            raise ValueError("LayerNaming requires at least one layer prefix")
        if len(set(self.prefixes)) != len(self.prefixes):
            raise ValueError("LayerNaming layer prefixes must be unique")
        # A prefix that starts another prefix makes ownership ambiguous. Every
        # supported layout ends the prefix with ``.``, so ``layers.1.`` never
        # collides with ``layers.10.``.
        ordered = sorted(self.prefixes)
        for left, right in zip(ordered, ordered[1:]):
            if right.startswith(left):
                raise ValueError(
                    f"ambiguous layer prefixes: {left!r} is a prefix of {right!r}"
                )

    # -- construction --------------------------------------------------------
    @classmethod
    def from_adapter(cls, adapter: Any, num_layers: int) -> "LayerNaming":
        return cls([adapter.get_layer_prefix(i) for i in range(int(num_layers))])

    @property
    def num_layers(self) -> int:
        return len(self.prefixes)

    # -- lookup --------------------------------------------------------------
    def layer_of(self, name: str) -> Optional[int]:
        for idx, prefix in enumerate(self.prefixes):
            if name.startswith(prefix):
                return idx
        return None

    def bucket_of(self, name: str) -> Optional[int]:
        """Alias with an explicit name: ``None`` means the global bucket."""
        return self.layer_of(name)

    def is_layer_name(self, name: str) -> bool:
        return self.layer_of(name) is not None

    def keys_of_layer(self, names: Iterable[str], layer_idx: int) -> List[str]:
        prefix = self.prefixes[layer_idx]
        return [n for n in names if n.startswith(prefix)]

    def bucketize(self, names: Iterable[str]) -> Dict[Optional[int], List[str]]:
        """Group names into ``{layer_idx | None: [name, ...]}`` preserving order."""
        out: Dict[Optional[int], List[str]] = {}
        for name in names:
            out.setdefault(self.layer_of(name), []).append(name)
        return out

    # -- diagnostics ---------------------------------------------------------
    def mismatched_layer_ids(self, names: Iterable[str]) -> List[Tuple[str, int, Optional[int]]]:
        """Names whose ``layers.N`` regex id disagrees with prefix ownership."""
        out: List[Tuple[str, int, Optional[int]]] = []
        for name in names:
            m = _LAYER_RE.search(name)
            if m is None:
                continue
            regex_id = int(m.group(1))
            if self.layer_of(name) is None and not name.startswith("mtp"):
                # Non-layer namespaces (``mtp.layers.0``, ``visual.blocks.0``)
                # legitimately carry a ``layers.N``-looking segment.
                continue
            if self.layer_of(name) != regex_id:
                out.append((name, regex_id, self.layer_of(name)))
        return out
