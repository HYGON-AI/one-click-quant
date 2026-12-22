# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""RTN execution backend, sharing exact codes/scales with search and packing."""

from contextlib import contextmanager
import types

import torch
from torch import nn

from preprocess.online.base import QuantizationBackend
from preprocess.online.distributed import coordinated


class RTNBackend(QuantizationBackend):
    def __init__(self, specs, *, chunk_rows=256, adapter=None):
        self.specs, self.chunk_rows, self.adapter = specs, chunk_rows, adapter

    def prepare(self, layer, replay):
        modules = dict(layer.named_modules())
        pre = replay.prefix + "."
        for name, spec in self.specs.items():
            if name.startswith(pre) and spec.bits is not None and replay.adapter.owns_module(name):
                mod = modules.get(name[len(pre):])
                if not isinstance(mod, nn.Linear) and not (
                    self.adapter is not None
                    and getattr(self.adapter, "supports_rtn_target", lambda *_: False)(name, mod)
                ):
                    raise ValueError(f"RTN QDQ target {name} needs an nn.Linear execution adapter")

    @contextmanager
    def execution(self, layer, prefix):
        original = []
        extra_restore = None
        try:
            def install():
                for name, module in layer.named_modules():
                    spec = self.specs.get(prefix + "." + name)
                    if spec is None or spec.bits is None:
                        continue
                    if not isinstance(module, nn.Linear):
                        raise ValueError(f"unsupported RTN executable target {prefix}.{name}")
                    chunk = self.chunk_rows
                    # The transformed weight is immutable throughout this layer's
                    # replay. Preserve the old FP32 QDQ math, but run SSZ once per
                    # row chunk rather than once per calibration sample.
                    # W4 SSZ experts can cache the codes and scale exactly,
                    # without holding a second whole layer of FP32 weights.
                    compact = getattr(spec, "ssz_keep_codes", False)
                    qweight = torch.empty(module.weight.shape, dtype=torch.int8 if compact else torch.float32,
                                          device=module.weight.device)
                    scales = None
                    if compact:
                        scales = torch.empty((module.out_features, 1), dtype=torch.float32,
                                             device=module.weight.device)
                    for start in range(0, module.out_features, chunk):
                        end = min(start + chunk, module.out_features)
                        if compact:
                            codes, scale = spec.ssz_codes_and_scale(module.weight[start:end])
                            qweight[start:end].copy_(codes)
                            scales[start:end].copy_(scale)
                        else:
                            qweight[start:end].copy_(spec.weight(module.weight[start:end]))
                    # Restore the actual instance attribute, including absence of one.
                    original.append((module, module.__dict__.get("forward")))

                    def forward(mod, x, spec=spec, chunk=chunk, qweight=qweight, scales=scales):
                        qa = spec.activation(x)
                        output = torch.empty((*x.shape[:-1], mod.out_features), device=x.device, dtype=x.dtype)
                        for start in range(0, mod.out_features, chunk):
                            end = min(start + chunk, mod.out_features)
                            weight = qweight[start:end]
                            if scales is not None:
                                weight = weight.float() * scales[start:end]
                            value = qa @ weight.T
                            if mod.bias is not None:
                                value += mod.bias[start:end].float()
                            output[..., start:end] = value.to(x.dtype)
                        return output

                    module.forward = types.MethodType(forward, module)

            coordinated("install-rtn-execution", install)
            if self.adapter is not None and hasattr(self.adapter, "install_rtn_execution"):
                extra_restore = coordinated(
                    "install-rtn-extra-execution",
                    lambda: self.adapter.install_rtn_execution(layer, prefix, self.specs),
                )
            yield
        finally:
            for module, forward in original:
                if forward is None:
                    del module.forward
                else:
                    module.forward = forward
            if extra_restore is not None:
                extra_restore()
