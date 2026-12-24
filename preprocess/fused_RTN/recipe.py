"""Recipe loading + phase gates for the fused RTN entry.

Adapted from ``preprocess/fused_MOEQuant/recipe_gate.py``; diagnostics renamed
for this package. The recipe itself is the same YAML consumed by the shared
``preprocess`` transforms (``kimi_k31_pro.yaml``).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List

logger = logging.getLogger(__name__)

FUSED_PHASE = "RTN-1"

_QUAROT = {"quarot"}
_FLEX = {"flex_awq_ssz", "flex_smooth_quant", "flex_smooth"}


def load_recipe(path: str) -> Dict[str, Any]:
    try:
        import yaml
    except ImportError as e:  # pragma: no cover - PyYAML is a hard dep elsewhere
        raise ImportError(
            "fused_RTN requires PyYAML to load --preprocess-recipe"
        ) from e
    with open(path, encoding="utf-8") as f:
        recipe = yaml.safe_load(f) or {}
    if not isinstance(recipe, dict):
        raise TypeError(f"recipe must be a mapping, got {type(recipe)}")
    return recipe


def transform_names(recipe: Dict[str, Any]) -> List[str]:
    raw = recipe.get("transforms") or []
    if not isinstance(raw, list):
        raise TypeError(f"recipe.transforms must be a list, got {type(raw)}")
    return [str(x).strip() for x in raw if str(x).strip()]


def flex_transform_names(recipe: Dict[str, Any]) -> List[str]:
    out: List[str] = []
    for name in transform_names(recipe):
        if name in _FLEX or name.startswith("flex_"):
            out.append("flex_smooth_quant" if name == "flex_smooth" else name)
    return out


def assert_no_quarot_layer_smoke_limits(recipe: Dict[str, Any]) -> None:
    """Reject ``quarot.max_layers`` / ``max_experts``.

    The fused entry walks every layer; truncating QuaRot pairs would leave later
    blocks unrotated while packing continues -> rotation-space split.
    """
    qcfg = recipe.get("quarot") or {}
    if not isinstance(qcfg, dict):
        return
    bad = [k for k in ("max_layers", "max_experts") if qcfg.get(k) is not None]
    if bad:
        raise ValueError(
            "fused_RTN rejects quarot."
            + "/".join(bad)
            + ": every layer is processed by this entry; smoke limits would "
            "leave later blocks unrotated while packing continues. Unset these "
            "fields or use the two-stage preprocess path."
        )


def validate_recipe(recipe: Dict[str, Any]) -> List[str]:
    """Return transform names after enforcing fused-entry gates."""
    names = transform_names(recipe)
    unknown: List[str] = []
    from preprocess.transforms import TRANSFORM_REGISTRY

    for name in names:
        if name not in TRANSFORM_REGISTRY:
            unknown.append(name)
    if unknown:
        raise ValueError(
            f"fused_RTN: unknown transform(s) {unknown}; registered: "
            f"{sorted(TRANSFORM_REGISTRY)}"
        )
    if any(n in _QUAROT for n in names):
        assert_no_quarot_layer_smoke_limits(recipe)
    return names


def assert_tp_one(tp_size: int | None) -> None:
    """The fused entry is EP-only (TP must be 1)."""
    if tp_size is None:
        return
    if int(tp_size) != 1:
        raise ValueError(
            f"fused_RTN only supports TP=1 (got tp={tp_size}). Use EP via torchrun."
        )


def is_global_rank0() -> bool:
    """True for single-process or torchrun rank 0 (before or after dist init)."""
    import os

    try:
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            return dist.get_rank() == 0
    except Exception:  # noqa: BLE001 - torch may be absent during --dry-run
        pass
    for key in ("RANK", "LOCAL_RANK"):
        if key in os.environ:
            try:
                return int(os.environ[key]) == 0
            except ValueError:
                return True
    return True


def assert_save_dir_policy(
    save_dir: str, *, model_dir: str, overwrite: bool, resume: bool = False,
) -> None:
    if overwrite and resume:
        raise ValueError("--resume conflicts with --overwrite-save-dir")
    p = Path(save_dir)
    source, output = Path(model_dir).resolve(), p.resolve()
    if output == source or output in source.parents or source in output.parents:
        raise ValueError(f"--save-dir must not overlap --model: {output} and {source}")
    if overwrite and (p.is_symlink() or output == Path.cwd() or output in Path.cwd().parents):
        raise ValueError(f"Refusing to clear a symlink, working directory or its ancestor: {p}")
    if not p.exists():
        return
    if not p.is_dir():
        raise ValueError(f"--save-dir exists but is not a directory: {p}")
    if resume:
        # resume.start checks ownership and the exact signature under a lock.
        return
    if any(p.iterdir()) and not overwrite:
        raise ValueError(
            f"--save-dir is non-empty: {p}. Pass --overwrite-save-dir to clear it, "
            "or choose a new path."
        )


def clear_save_dir(save_dir: str) -> None:
    import shutil

    p = Path(save_dir)
    if p.is_dir():
        shutil.rmtree(p)
    p.mkdir(parents=True, exist_ok=True)


def prepare_save_dir(save_dir: str, *, model_dir: str, overwrite: bool) -> None:
    """Create/clear ``save_dir`` on rank0 only; barrier afterwards when EP>1."""
    if not is_global_rank0():
        return
    assert_save_dir_policy(save_dir, model_dir=model_dir, overwrite=overwrite)
    if overwrite:
        clear_save_dir(save_dir)
    else:
        Path(save_dir).mkdir(parents=True, exist_ok=True)
