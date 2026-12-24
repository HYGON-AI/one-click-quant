"""Layer-scoped checkpoint materialisation (physical tensors -> logical BF16).

The fused RTN entry never builds a model. For each decoder block it asks the
MoE-Quant ``loading_utils`` helpers for the block's *logical* tensors, which
also performs the MXFP4 / FP8 dequantisation (the same code path the
``pack_quantized_model.py`` packer uses), then hands them to the transforms.
"""

from __future__ import annotations

import logging
from typing import Dict, Iterable, List, Optional, Set, Tuple

import torch

from preprocess.fused_RTN.moe_quant_path import ensure_moe_quant_on_path

logger = logging.getLogger(__name__)

#: safetensors dtype strings that are cast to the model dtype (everything else
#: is a buffer and must keep its integer/bool dtype byte-for-byte).
_FLOAT_DTYPES = {"F64", "F32", "F16", "BF16", "F8_E4M3", "F8_E5M2"}

_PACKED_SUFFIX = ".weight_packed"
_SCALE_SUFFIX = ".weight_scale"
_FP8_SCALE_SUFFIX = "_scale_inv"


def logical_tensor_keys(
    weight_map: Dict[str, str],
    prefix: str = "",
) -> Set[str]:
    """Map index keys under ``prefix`` to logical tensor names.

    * ``foo.weight_packed`` + ``foo.weight_scale`` (MXFP4)  -> ``foo.weight``
    * ``foo.weight_scale_inv`` (FP8 block scale)            -> dropped
    * everything else                                       -> kept verbatim
    """
    packed_bases = {
        key[: -len("_packed")] for key in weight_map if key.endswith(_PACKED_SUFFIX)
    }
    out: Set[str] = set()
    for key in weight_map:
        if prefix and not key.startswith(prefix):
            continue
        if key.endswith(_PACKED_SUFFIX):
            out.add(key[: -len("_packed")])
            continue
        if key.endswith(_SCALE_SUFFIX):
            base = key[: -len(_SCALE_SUFFIX)]
            if f"{base}.weight_packed" in weight_map:
                continue
            out.add(key)
            continue
        if key.endswith(_FP8_SCALE_SUFFIX):
            continue
        out.add(key)
    return out


def logical_source_keys(weight_map: Dict[str, str]) -> Set[str]:
    """Logical key set of the whole checkpoint (for pack coverage checks)."""
    return logical_tensor_keys(weight_map, prefix="")


class LayerLoader:
    """Materialise logical tensors for one layer at a time and release them."""

    def __init__(
        self,
        *,
        model_dir: str,
        weight_map: Dict[str, str],
        mq_adapter,
        dtype: torch.dtype,
        device: torch.device = torch.device("cpu"),
    ):
        ensure_moe_quant_on_path()
        from src import loading_utils  # noqa: WPS433 — MoE-Quant library

        self._lu = loading_utils
        self.model_dir = model_dir
        self.weight_map = weight_map
        self.adapter = mq_adapter
        self.dtype = dtype
        self.device = device
        self.param_buffer: Dict[str, torch.Tensor] = {}
        self.loaded_shards: Set[str] = set()
        #: keys whose checkpoint dtype is *not* floating point (int/bool
        #: buffers such as ``ple_embedding.ngram_heads_offsets``). The
        #: MoE-Quant loader casts everything to the model dtype, which would
        #: turn them into BF16 and break byte-compatibility with the pack.
        self._nonfloat_keys: Optional[Set[str]] = None

    def materialize(self, logical_keys: Iterable[str]) -> Dict[str, torch.Tensor]:
        keys = [k for k in logical_keys if k in self.weight_map or _is_packed_source(k, self.weight_map)]
        if not keys:
            return {}
        # Precise loading: only the tensors of this layer/slice are read from
        # disk. ``ensure_model_params_loaded`` would pull every tensor of the
        # touched shards (14 GiB each — mostly experts owned by other EP ranks).
        physical = self._lu.expand_model_keys(keys, self.weight_map, self.adapter)
        self._lu.ensure_params_loaded(
            self.model_dir,
            self.param_buffer,
            physical,
            self.weight_map,
            self.loaded_shards,
            include_fp8_scales=True,
            load_only_required_tensors=True,
        )
        if self.device.type == "cuda" and getattr(self.adapter, "materialize_on_device", False):
            # Transfer packed bytes before expanding MXFP4, in checkpoint order.
            for key in sorted(physical):
                self.param_buffer[key] = self.param_buffer[key].to(self.device)
        out = self._lu.materialize_model_state_dict(
            self.param_buffer,
            keys,
            self.weight_map,
            self.adapter,
            self.dtype,
        )
        self._restore_nonfloat(keys, out)
        return out

    # -- dtype fidelity ----------------------------------------------------
    def _scan_nonfloat_keys(self) -> Set[str]:
        """Checkpoint keys stored as int/bool (header-only scan, cached)."""
        from safetensors import safe_open

        by_shard: Dict[str, List[str]] = {}
        for key, shard in self.weight_map.items():
            by_shard.setdefault(shard, []).append(key)
        found: Set[str] = set()
        for shard, keys in by_shard.items():
            try:
                with safe_open(f"{self.model_dir}/{shard}", framework="pt") as handle:
                    for key in keys:
                        try:
                            dtype = str(handle.get_slice(key).get_dtype()).upper()
                        except Exception:  # noqa: BLE001 - key not in this shard
                            continue
                        if dtype not in _FLOAT_DTYPES:
                            found.add(key)
            except Exception:  # noqa: BLE001 - unreadable shard: no int buffers
                logger.debug("dtype scan skipped shard %s", shard)
        logger.info("checkpoint integer/bool tensors: %s", len(found))
        return found

    def _restore_nonfloat(self, keys: Iterable[str], out: Dict[str, torch.Tensor]) -> None:
        """Re-read int/bool tensors so their dtype survives the BF16 cast."""
        from safetensors import safe_open

        if self._nonfloat_keys is None:
            self._nonfloat_keys = self._scan_nonfloat_keys()
        wanted = [k for k in keys if k in out and k in self._nonfloat_keys]
        if not wanted:
            return
        by_shard: Dict[str, List[str]] = {}
        for key in wanted:
            by_shard.setdefault(self.weight_map[key], []).append(key)
        for shard, shard_keys in by_shard.items():
            with safe_open(f"{self.model_dir}/{shard}", framework="pt") as handle:
                available = set(handle.keys())
                for key in shard_keys:
                    if key not in available:
                        continue
                    out[key] = handle.get_tensor(key)

    def release(self, logical_keys: Iterable[str]) -> None:
        """Drop the logical + physical tensors of ``logical_keys`` from the buffer."""
        keys = list(logical_keys)
        try:
            physical = self._lu.expand_model_keys(keys, self.weight_map, self.adapter)
        except Exception:  # noqa: BLE001 - best-effort eviction
            physical = set(keys)
        for key in physical:
            self.param_buffer.pop(key, None)
            self.param_buffer.pop(f"{key}{_FP8_SCALE_SUFFIX}", None)
        for key in keys:
            self.param_buffer.pop(key, None)

    def clear(self) -> None:
        self.param_buffer.clear()
        self.loaded_shards.clear()


def tensor_sizes(
    model_dir: str,
    weight_map: Dict[str, str],
    keys: Iterable[str],
    *,
    cache: Optional[Dict[str, int]] = None,
) -> Dict[str, int]:
    """Per-key tensor byte sizes from safetensors headers (no data read).

    Headers are tiny compared with the shards, so this is cheap even for a
    169-shard checkpoint. Unknown keys report 0.
    """
    from safetensors import safe_open

    cache = cache if cache is not None else {}
    missing = [k for k in keys if k not in cache]
    by_shard: Dict[str, List[str]] = {}
    aliases: Dict[str, str] = {}
    for key in missing:
        shard = weight_map.get(key)
        lookup = key
        if shard is None and key.endswith(".weight"):
            packed = f"{key[: -len('.weight')]}.weight_packed"
            if packed in weight_map:
                lookup, shard = packed, weight_map[packed]
                aliases[key] = packed
        if shard is None:
            cache[key] = 0
            continue
        by_shard.setdefault(shard, []).append(lookup)
    for shard, lookups in by_shard.items():
        with safe_open(f"{model_dir}/{shard}", framework="pt", device="cpu") as handle:
            for name in lookups:
                sl = handle.get_slice(name)
                nbytes = 1
                for dim in sl.get_shape():
                    nbytes *= int(dim)
                nbytes *= _dtype_size(sl.get_dtype())
                cache[name] = nbytes
    out: Dict[str, int] = {}
    for key in keys:
        out[key] = cache.get(key, cache.get(aliases.get(key, ""), 0))
    return out


def _dtype_size(dtype: str) -> int:
    """Bytes per element of a safetensors dtype string."""
    table = {
        "F64": 8, "F32": 4, "F16": 2, "BF16": 2, "F8_E4M3": 1, "F8_E5M2": 1,
        "I64": 8, "I32": 4, "I16": 2, "I8": 1, "U8": 1, "BOOL": 1,
    }
    name = str(dtype).replace("torch.", "").upper()
    if name not in table:
        return 2
    return table[name]


def plan_groups(
    keys: List[str],
    sizes: Dict[str, int],
    *,
    budget_bytes: int,
) -> List[List[str]]:
    """Split ``keys`` into consecutive groups under ``budget_bytes`` (host/device).

    A single key larger than the budget becomes its own group (callers must be
    able to hold at least one tensor).
    """
    if budget_bytes <= 0 or not keys:
        return [list(keys)] if keys else []
    groups: List[List[str]] = []
    current: List[str] = []
    current_bytes = 0
    for key in keys:
        nbytes = int(sizes.get(key, 0))
        if current and current_bytes + nbytes > budget_bytes:
            groups.append(current)
            current, current_bytes = [], 0
        current.append(key)
        current_bytes += nbytes
    if current:
        groups.append(current)
    return groups


def _is_packed_source(logical_key: str, weight_map: Dict[str, str]) -> bool:
    if logical_key in weight_map:
        return True
    if not logical_key.endswith(".weight"):
        return False
    base = logical_key[: -len(".weight")]
    packed = f"{base}.weight_packed"
    return packed in weight_map or f"{base}.weight_scale" in weight_map


def restrict_to_owned(
    keys: Iterable[str],
    *,
    prefix: str,
    expert_range: Optional[tuple[int, int]],
    parse_expert_id,
) -> List[str]:
    """Keep non-expert keys plus expert keys owned by this EP rank."""
    if expert_range is None:
        return list(keys)
    start, end = expert_range
    out: List[str] = []
    for key in keys:
        eid = parse_expert_id(key)
        if eid is None or start <= eid < end:
            out.append(key)
    return out
