# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Quantization math shared by Flex search and the streaming pack writer."""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import asdict
import hashlib
import json

import torch

from preprocess.fused_RTN.rtn import rtn_channelwise, rtn_channelwise_fp8, ssz_channelwise


@dataclass(frozen=True)
class QuantSpec:
    bits: int | None = 8
    round_scale_bf16: bool = False
    weight_dtype: str = "int8"
    weight_method: str = "rtn"
    ssz_step: int = 10
    ssz_keep_codes: bool = False

    def __post_init__(self):
        if self.bits not in (None, 4, 8):
            raise ValueError(f"unsupported RTN bits: {self.bits}")
        if self.weight_dtype not in ("int8", "fp8"):
            raise ValueError(f"unsupported weight dtype: {self.weight_dtype}")
        if self.weight_dtype == "fp8" and self.bits not in (None, 8):
            raise ValueError("FP8 requires 8-bit weights")
        if self.weight_method not in ("rtn", "ssz"):
            raise ValueError(f"unsupported weight method: {self.weight_method}")
        if int(self.ssz_step) < 1:
            raise ValueError("ssz_step must be positive")
        if self.weight_dtype == "fp8" and self.weight_method == "ssz":
            raise ValueError("SSZ is an integer weight method and cannot be used with FP8")
        if self.ssz_keep_codes and (self.bits != 4 or self.weight_method != "ssz"):
            raise ValueError("ssz_keep_codes requires W4 SSZ")

    def ssz_codes_and_scale(self, tensor):
        return ssz_channelwise(
            tensor, self.bits,
            step=self.ssz_step,
            round_scale_bf16=self.round_scale_bf16,
            keep_codes=self.ssz_keep_codes,
        )

    @torch.no_grad()
    def weight(self, tensor):
        if self.bits is None:
            return tensor.float()
        if self.weight_dtype == "fp8":
            codes, scale = rtn_channelwise_fp8(tensor, round_scale_bf16=self.round_scale_bf16)
        elif self.weight_method == "ssz":
            codes, scale = self.ssz_codes_and_scale(tensor)
        else:
            codes, scale = rtn_channelwise(tensor, self.bits, round_scale_bf16=self.round_scale_bf16)
        return codes.float() * scale

    @torch.no_grad()
    def pack(self, tensor, *, chunk_rows: int = 0):
        """Pack with the exact quantizer used by :meth:`weight`.

        Keeping this entry point on ``QuantSpec`` prevents the search/replay
        path and the final writer from drifting apart when a new weight method
        is added.
        """
        if self.bits is None:
            raise ValueError("cannot pack a floating QuantSpec")
        from preprocess.fused_RTN.rtn import pack_slimquant_rtn
        return pack_slimquant_rtn(
            tensor,
            self.bits,
            round_scale_bf16=self.round_scale_bf16,
            chunk_rows=chunk_rows,
            weight_dtype=self.weight_dtype,
            weight_method=self.weight_method,
            ssz_step=self.ssz_step,
            ssz_keep_codes=self.ssz_keep_codes,
        )

    @torch.no_grad()
    def activation(self, tensor):
        # Dynamic scales/rounding are computed in FP32 even when the live layer
        # supplies BF16 inputs. Search inputs were already FP32.
        tensor = tensor.float()
        if self.bits is None:
            return tensor
        if self.weight_dtype == "fp8":
            limit = torch.finfo(torch.float8_e4m3fn).max
            scale = tensor.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / limit
            return (tensor / scale).clamp(-limit, limit).to(torch.float8_e4m3fn).float() * scale
        return quantize_int8_sym(tensor)


@torch.no_grad()
def quantize_int8_sym(tensor: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Canonical per-token symmetric INT8 QDQ used by search and runtime.

    ModelSlim's symmetric INT8 range is ``[-127, 127]``.  Keeping this helper
    in the shared quantization module prevents Smooth/AWQ search, online replay
    and the final pack verifier from silently using different ranges.
    """
    tensor = tensor.float()
    scale = tensor.abs().amax(dim=dim, keepdim=True).clamp(min=1e-12) / 127.0
    codes = torch.round(tensor / scale).clamp(-127, 127)
    return codes * scale


def module_spec(ctx, module, *, default_bits=8, default_weight_method="rtn",
                default_ssz_step=10, use_plan=True):
    """Unplanned consumers stay floating, but still receive equivalence scales."""
    specs = ctx.extras.get("quant_specs")
    if specs is not None and use_plan:
        return specs.get(module, QuantSpec(bits=None))
    return QuantSpec(bits=default_bits, weight_method=default_weight_method,
                     ssz_step=int(default_ssz_step))


def plan_specs(plan, round_scale_bf16):
    method_for = getattr(plan, "method_for", lambda _name: "rtn")
    step_for = getattr(plan, "ssz_step_for", lambda _name: 10)
    keep_int4 = getattr(plan, "ssz_keep_int4_codes", False)
    return {name: QuantSpec(bits, round_scale_bf16, plan.weight_dtype,
                            method_for(name), step_for(name),
                            ssz_keep_codes=keep_int4 and bits == 4)
            for name, bits in plan.bits.items()}


def specs_digest(specs):
    payload = {name: asdict(spec) for name, spec in sorted(specs.items())}
    # Separate Kimi's strict SSZ stopping rule from older tolerance-based
    # caches, without invalidating plans that do not use this mode.
    for fields in payload.values():
        if fields.get("ssz_keep_codes"):
            fields["ssz_stop"] = "no_improvement"
        else:
            fields.pop("ssz_keep_codes", None)
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
