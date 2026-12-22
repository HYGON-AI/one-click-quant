# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""The boundary between orchestration, model execution, and quantization."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import torch


def copy_tree(value, device="cpu"):
    """Independent replay state; reject opaque mutable state instead of aliasing it."""
    if isinstance(value, torch.Tensor):
        return value.detach().to(device=device, copy=True)
    if isinstance(value, dict):
        return {k: copy_tree(v, device) for k, v in value.items()}
    if isinstance(value, list):
        return [copy_tree(v, device) for v in value]
    if isinstance(value, tuple):
        return tuple(copy_tree(v, device) for v in value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"unsupported replay state {type(value)}; adapt it to tensors/containers")


@dataclass
class LayerBatch:
    hidden: torch.Tensor
    mask: torch.Tensor | None = None
    positions: torch.Tensor | None = None
    state: Any = None

    def copy(self, device="cpu"):
        return LayerBatch(*(copy_tree(v, device) for v in
                            (self.hidden, self.mask, self.positions, self.state)))

    def payload(self):
        return dict(hidden=self.hidden, mask=self.mask, positions=self.positions, state=self.state)


def bind_weights(module, weights, prefix):
    """Bind one store to a meta/live layer without allocating a second layer copy."""
    expected = module.state_dict()
    state = {}
    for name, destination in expected.items():
        key = prefix + "." + name
        if not weights.has(key):
            raise ValueError(f"missing runtime weight {key}")
        source = weights.get(key)
        if source.shape != destination.shape:
            raise ValueError(f"runtime shape mismatch for {key}: {source.shape} != {destination.shape}")
        state[name] = source.to(dtype=destination.dtype)
    module.load_state_dict(state, strict=True, assign=True)
    missing = [n for n, b in module.named_buffers() if b.is_meta]
    if missing:
        raise ValueError(f"model adapter must initialize nonpersistent buffers: {missing}")
    module.eval()


class LayerModelAdapter(ABC):
    """Only model-specific code may interpret names, routing, masks, or state."""

    name = ""

    @abstractmethod
    def prepare_inputs(self, samples, loader, device) -> list[LayerBatch]:
        """Create CPU-offloaded first-layer inputs from tokenized samples."""

    @abstractmethod
    def build_layer(self, index, weights, prefix, device):
        """Build just this layer and bind the store; no whole-model allocation."""

    @abstractmethod
    def forward(self, layer, batch: LayerBatch) -> LayerBatch:
        """Return output AND corresponding cross-layer state from this execution."""

    def bind(self, layer, weights, prefix):
        bind_weights(layer, weights, prefix)

    def observation_mask(self, name, value, batch):
        return batch.mask

    def attach_observers(self, layer, collector, prefix, batch):
        collector.attach(layer, prefix=prefix,
                         mask_provider=lambda name, value: self.observation_mask(name, value, batch))

    def identity(self):
        return {"adapter": self.name, "version": 1}

    def owns_module(self, name):
        return True


class QuantizationBackend(ABC):
    """Future backends get full replay access, not just bounded activation samples."""

    def prepare(self, layer, replay):
        """May replay all batches to collect algorithm-specific statistics."""

    @abstractmethod
    def execution(self, layer, prefix):
        """Temporarily make this layer executable under final quantization math."""
        raise NotImplementedError


MODEL_ADAPTERS = {}


def register_model_adapter(name, factory):
    if name in MODEL_ADAPTERS and MODEL_ADAPTERS[name] is not factory:
        raise ValueError(f"duplicate calibration adapter {name}")
    MODEL_ADAPTERS[name] = factory


def get_model_adapter(name, **kwargs):
    # Registration is local; import only the requested adapter so a Kimi-only
    # checkout does not require unrelated model runtimes.
    if name in {"kimi", "kimi_k3", "kimi_k31_pro"}:
        from . import kimi  # noqa: F401
    if name not in MODEL_ADAPTERS:
        raise ValueError(f"no online calibration adapter {name!r}; registered={sorted(MODEL_ADAPTERS)}")
    return MODEL_ADAPTERS[name](**kwargs)
