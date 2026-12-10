"""EP collective helpers so rank-local failures cannot hang peer ranks.

Copied from ``preprocess/fused_MOEQuant/ep_sync.py``.
"""

from __future__ import annotations

from typing import Any, List, Optional


def sync_ep_outcome(local_error: Optional[Exception], dist_utils: Any) -> None:
    """All ranks must call this after a phase that may fail on a subset of ranks.

    Gathers error strings via ``all_gather_object``. If any rank reported an
    error, every rank raises ``ValueError`` with the first failure message
    (avoids barrier-after-rank0-raise deadlocks).
    """
    msg: Optional[str] = None
    if local_error is not None:
        msg = f"{type(local_error).__name__}: {local_error}"

    if not dist_utils.is_dist_available_and_initialized():
        if local_error is not None:
            raise ValueError(msg) from local_error
        return

    world = dist_utils.get_world_size()
    if world <= 1:
        if local_error is not None:
            raise ValueError(msg) from local_error
        return

    import torch.distributed as dist

    gathered: List[Optional[str]] = [None] * world
    dist.all_gather_object(gathered, msg)
    failures = [m for m in gathered if m]
    if not failures:
        return
    chosen = gathered[0] if gathered[0] else failures[0]
    raise ValueError(f"EP sync failed: {chosen}")


def gather_objects(payload: Any, dist_utils: Any) -> List[Any]:
    """All-gather one picklable payload per rank (identity when not distributed)."""
    if not dist_utils.is_dist_available_and_initialized():
        return [payload]
    import torch.distributed as dist

    world = dist_utils.get_world_size()
    gathered: List[Any] = [None] * world
    dist.all_gather_object(gathered, payload)
    return gathered
