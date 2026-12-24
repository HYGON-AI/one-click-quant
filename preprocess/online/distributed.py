# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Coordinate phase failures, including failures before a nested EP collective."""

import torch
import torch.distributed as dist


class CoordinatedError(ValueError):
    pass


def coordinated(phase, fn):
    error, result = None, None
    try:
        result = fn()
    except CoordinatedError:
        # The inner phase already notified every rank. Do not enter a second collective.
        raise
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        cause = exc
    if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
        reports = [None] * dist.get_world_size()
        dist.all_gather_object(reports, (phase, error))
        if any(e for _, e in reports) or any(p != phase for p, _ in reports):
            raise CoordinatedError(f"calibration phase failed: {reports}")
    elif error:
        raise CoordinatedError(f"{phase}: {error}") from cause
    return result


def sum_tensor(tensor):
    if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
        # Gloo CPU transport also works on ROCm builds without Gloo CUDA support.
        value = tensor.cpu() if dist.get_backend() == "gloo" and tensor.is_cuda else tensor
        dist.all_reduce(value)
        if value is not tensor:
            tensor.copy_(value)
    return tensor
