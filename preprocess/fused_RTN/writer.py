"""Transactional shard writer (packed tensors -> ``shard-XXXXX.safetensors``).

Copied from ``preprocess/fused_MOEQuant/online_pack.py`` (``OnlinePackWriter``),
trimmed to the RTN path: tensors are added already packed, and ``merge_ranks``
renames the provisional shards to ``model-*-of-*.safetensors``.
"""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

import torch

logger = logging.getLogger(__name__)


def _tensor_nbytes(t: torch.Tensor) -> int:
    return int(t.numel() * t.element_size())


class ShardWriter:
    """Accumulate tensors and flush safetensors shards by size budget."""

    def __init__(
        self,
        out_dir: str | Path,
        *,
        max_shard_bytes: int = 4 * 1024**3,
    ):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.max_shard_bytes = max(int(max_shard_bytes), 1)
        self.pending: Dict[str, torch.Tensor] = {}
        self.pending_bytes = 0
        self.weight_map: Dict[str, str] = {}
        self.layer_bits: Dict[str, int] = {}
        self._shard_idx = 0

    @staticmethod
    def shard_name(index: int) -> str:
        return f"shard-{index:05d}.safetensors"

    def restore_shard(self, name: str, keys: Iterable[str], bits: Dict[str, int]) -> None:
        """Rebuild the local index from a committed header, without loading data."""
        if self.pending or name != self.shard_name(self._shard_idx + 1):
            raise ValueError(f"unexpected shard while restoring: {name}")
        for key in keys:
            if key in self.weight_map:
                raise ValueError(f"duplicate key during resume: {key}")
            self.weight_map[key] = name
            if key.endswith(".weight_scale"):
                module = key.removesuffix(".weight_scale")
                if module in bits:
                    self.layer_bits[module] = bits[module]
        self._shard_idx += 1

    def add(
        self,
        tensors: Dict[str, torch.Tensor],
        *,
        bits_by_module: Optional[Dict[str, int]] = None,
        flush_now: bool = False,
    ) -> None:
        for key, tensor in tensors.items():
            if key in self.weight_map or key in self.pending:
                raise ValueError(f"ShardWriter: duplicate key {key!r}")
            cpu = tensor.detach().to("cpu").contiguous()
            self.pending[key] = cpu
            self.pending_bytes += _tensor_nbytes(cpu)
        if bits_by_module:
            for mod, bits in bits_by_module.items():
                prev = self.layer_bits.get(mod)
                if prev is not None and prev != bits:
                    raise ValueError(
                        f"ShardWriter: conflicting bits for {mod}: {prev} vs {bits}"
                    )
                self.layer_bits[mod] = int(bits)
        if flush_now or self.pending_bytes >= self.max_shard_bytes:
            self.flush()

    def flush(self) -> None:
        if not self.pending:
            return
        self._shard_idx += 1
        name = self.shard_name(self._shard_idx)
        tmp = self.out_dir / f"{name}.tmp"
        final = self.out_dir / name
        from safetensors.torch import save_file

        # Shared parallel filesystems (parastor / NFS) can return transient
        # EIO/ESTALE while another rank is writing; retry the whole flush
        # instead of failing a multi-hour run.
        attempts = 4
        for attempt in range(1, attempts + 1):
            try:
                save_file(self.pending, str(tmp))
                with open(tmp, "rb") as fh:
                    os.fsync(fh.fileno())
                os.replace(tmp, final)
                break
            except OSError as exc:
                if tmp.is_file():
                    try:
                        tmp.unlink()
                    except OSError:
                        pass
                if attempt == attempts:
                    raise
                backoff = 10 * attempt
                logger.warning(
                    "shard flush %s failed (%s); retry %s/%s in %ss",
                    final.name,
                    exc,
                    attempt,
                    attempts - 1,
                    backoff,
                )
                time.sleep(backoff)
        for key in self.pending:
            self.weight_map[key] = name
        logger.info(
            "shard flush: %s keys -> %s (%.2f GiB)",
            len(self.pending),
            final.name,
            self.pending_bytes / 1024**3,
        )
        self.pending.clear()
        self.pending_bytes = 0

    def close(self) -> Dict[str, Any]:
        self.flush()
        return {
            "weight_map": dict(self.weight_map),
            "layer_bits": dict(self.layer_bits),
            "shard_dir": str(self.out_dir),
        }

    @property
    def num_shards(self) -> int:
        return self._shard_idx
