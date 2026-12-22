"""Channel-wise RTN/SSZ quantization + slimquant_w4a8 packing.

Math mirrors ``utils/MoE-Quant/src/quant_utils.find_quantization_meta`` (the
symmetric GPTQ meta the packer consumes) and
``utils/MoE-Quant/pack_quantized_model.py::pack_weight(packing_format="slimquant")``:

* ``scale = absmax(row) / qmax_pos`` with ``qmax_pos = 2**(bits-1) - 1``
  (INT4 -> 7, INT8 -> 127), rounded to bf16 exactly like the GPTQ path;
* signed codes ``q = clamp(round(w / scale), -qmax_pos-1, qmax_pos)``;
* INT8  : ``weight`` int8 ``(N, K)`` + ``weight_scale`` float32;
* INT4  : nibble-packed int8 ``(N, K/2)`` with ``(even << 4) | odd`` and
  ``weight_scale = scale / 16`` (Marlin W4A8 promotes the high nibble as
  ``int8 * 16``, so the stored scale is divided by 16).

Everything runs on the compute device: FP8/MXFP4 sources contain many exact
``.5`` ties and CPU/GPU division can differ by 1 ulp, which would silently
change the codes.

Tensor rank
-----------
The channel axis is always the *last* dimension; leading dimensions are
independent rows. Fused MoE checkpoints store routed experts as
``[num_experts, out, in]`` (Qwen3.8 ``mlp.experts.gate_up_proj``), so a rank-3
weight is quantised row-wise over ``num_experts * out`` rows and packed back to
``[num_experts, out, in // 2]``. The reference Qwen packer
(``qwen38_flash_bf16_experts_to_int4.py``) uses ``amax(dim=-1)`` with the same
``(even << 4) | odd`` byte order, i.e. exactly this generalisation.

``round_scale_bf16``
--------------------
GPTQ-derived packs (Kimi-K3.1-Pro) store the scale as the bf16-rounded
``absmax / qmax``; the reference Qwen3.8 script keeps the fp32 scale. Both are
self-describing (the loader divides by whatever is stored), but a pack must
match the scheme it claims, so the adapter decides via
``round_scale_bf16``.
"""

from __future__ import annotations

from typing import Optional

import torch

__all__ = [
    "dequant_slimquant",
    "chunk_rows_for",
    "pack_fp8_rtn",
    "pack_int4_nibbles",
    "pack_slimquant_rtn",
    "rtn_channelwise",
    "ssz_channelwise",
    "rtn_channelwise_fp8",
]


def chunk_rows_for(
    in_features: int,
    *,
    budget_bytes: int = 128 * 1024**2,
) -> int:
    """Row slice that keeps the fp32 working set near ``budget_bytes``."""
    in_features = max(int(in_features), 1)
    return max(1, int(budget_bytes) // (4 * in_features))


def _qmax_pos(bits: int) -> float:
    if bits not in (4, 8):
        raise ValueError(f"slimquant RTN supports 4/8-bit weights, got {bits}")
    return float(2 ** (bits - 1) - 1)


def _as_rows(weight: torch.Tensor) -> tuple[torch.Tensor, tuple[int, ...]]:
    """``[..., N, K]`` -> ``([N', K], prefix_shape)``; the channel axis is last."""
    if weight.dim() < 2:
        raise ValueError(
            f"RTN expects a weight with rank >= 2, got {tuple(weight.shape)}"
        )
    return weight.reshape(-1, weight.shape[-1]), tuple(weight.shape[:-1])


@torch.no_grad()
def rtn_channelwise(
    weight: torch.Tensor,
    bits: int,
    *,
    round_scale_bf16: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(signed_codes, scale)`` with the code/scale rank of ``weight``.

    ``codes`` keeps ``weight``'s shape; ``scale`` has the trailing channel axis
    reduced to 1 (``[..., N, 1]``). With ``round_scale_bf16`` the scale is
    bf16-rounded (Marlin/GPTQ parity) and returned as float32 -- that rounding
    is *not* applied to the codes, so ``codes * scale`` reproduces the GPTQ
    reference exactly.
    """
    rows, prefix = _as_rows(weight)
    qmax_pos = _qmax_pos(bits)
    w = rows.to(dtype=torch.float32)
    absmax = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-12)
    scale = absmax / qmax_pos
    if round_scale_bf16:
        scale = scale.to(torch.bfloat16)
    scale = scale.to(torch.float32)
    q = torch.round(w / scale).clamp(-qmax_pos - 1, qmax_pos)
    return (
        q.to(torch.int8).reshape(*prefix, -1),
        scale.reshape(*prefix, 1),
    )


@torch.no_grad()
def ssz_channelwise(
    weight: torch.Tensor,
    bits: int,
    *,
    step: int = 10,
    round_scale_bf16: bool = True,
    keep_codes: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return per-output-channel Scan-Scale-Zero quantisation parameters.

    This is the symmetric per-channel SSZ update used by ModelSlim.  The
    initial scale is the min/max scale and every iteration performs a least
    squares scale update followed by re-quantisation.  A channel keeps its
    best scale independently, which is important for fused expert tensors.

    With ``keep_codes``, use the Kimi reference rule: continue while any
    channel improves, then round only the stored scale. The default uses
    the ModelSlim tolerances and recomputes codes from the storage scale.
    """
    if int(step) < 1:
        raise ValueError(f"SSZ step must be positive, got {step}")
    rows, prefix = _as_rows(weight)
    qmax_pos = _qmax_pos(bits)
    w = rows.to(dtype=torch.float32)
    scale = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-12) / qmax_pos
    q = torch.round(w / scale).clamp(-qmax_pos - 1, qmax_pos)
    best_scale = scale.clone()
    best_q = q.clone()
    best_mse = (w - best_q * best_scale).square().mean(dim=1, keepdim=True)

    # ModelSlim stops when every channel has converged.  Keeping a fixed upper
    # bound also makes the result deterministic across CPU and accelerator.
    for _ in range(int(step)):
        denom = q.square().sum(dim=1, keepdim=True).clamp(min=1e-30)
        current_scale = (w * q).sum(dim=1, keepdim=True) / denom
        current_scale = current_scale.clamp(min=1e-12)
        current_q = torch.round(w / current_scale).clamp(-qmax_pos - 1, qmax_pos)
        current_mse = (w - current_q * current_scale).square().mean(dim=1, keepdim=True)
        improved = current_mse < best_mse
        if keep_codes:
            # Small expert weights can improve even when the absolute MSE
            # delta is below 1e-10. Test the whole row chunk, as in 1218-01.
            converged = (~improved).all()
        else:
            delta = best_mse - current_mse
            converged = torch.logical_or(
                delta / best_mse.clamp(min=1e-4) < 1e-10,
                delta.abs() < 1e-10,
            ).all()
        best_scale = torch.where(improved, current_scale, best_scale)
        best_q = torch.where(improved, current_q, best_q)
        best_mse = torch.where(improved, current_mse, best_mse)
        q = current_q
        if bool(converged):
            break

    # Search, online replay and packing all consume this same pair.
    stored_scale = best_scale.to(torch.bfloat16) if round_scale_bf16 else best_scale
    stored_scale = stored_scale.to(torch.float32)
    stored_q = best_q if keep_codes else torch.round(w / stored_scale).clamp(-qmax_pos - 1, qmax_pos)
    return (
        stored_q.to(torch.int8).reshape(*prefix, -1),
        stored_scale.reshape(*prefix, 1),
    )


@torch.no_grad()
def rtn_channelwise_fp8(
    weight: torch.Tensor,
    *,
    round_scale_bf16: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-channel FP8 E4M3 (``float8_e4m3fn``) + fp32 scale.

    Aligns with ``templates/slimquant/helpers.py::weight_quant_fp8`` for 2D
    rows; generalises to ``[..., N, K]`` (fused experts ``[E, N, K]``) the same
    way INT RTN does. No nibble packing; ``K`` is unchanged.
    """
    rows, prefix = _as_rows(weight)
    qmax = float(torch.finfo(torch.float8_e4m3fn).max)
    w = rows.to(dtype=torch.float32)
    absmax = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-12)
    scale = absmax / qmax
    if round_scale_bf16:
        scale = scale.to(torch.bfloat16)
    scale = scale.to(torch.float32)
    q = torch.clamp(w / scale, -qmax, qmax).to(torch.float8_e4m3fn)
    return q.reshape(*prefix, -1), scale.reshape(*prefix, 1)


@torch.no_grad()
def pack_fp8_rtn(
    weight: torch.Tensor,
    *,
    round_scale_bf16: bool = False,
    chunk_rows: int = 0,
) -> dict[str, torch.Tensor]:
    """Quantise one weight to channel-wise FP8 E4M3 + fp32 ``weight_scale``."""
    rows, prefix = _as_rows(weight)
    n, k = rows.shape
    packed: Optional[torch.Tensor] = None
    scale: Optional[torch.Tensor] = None
    step = int(chunk_rows) if int(chunk_rows or 0) > 0 else n
    for start in range(0, n, step):
        end = min(start + step, n)
        codes, chunk_scale = rtn_channelwise_fp8(
            rows[start:end], round_scale_bf16=round_scale_bf16
        )
        if packed is None:
            packed = torch.empty(
                (n, k), dtype=torch.float8_e4m3fn, device=rows.device
            )
            scale = torch.empty((n, 1), dtype=torch.float32, device=rows.device)
        packed[start:end] = codes
        scale[start:end] = chunk_scale
        del codes, chunk_scale
    return {
        "weight": packed.reshape(*prefix, k),
        "weight_scale": scale.reshape(*prefix, 1),
    }


@torch.no_grad()
def pack_int4_nibbles(codes: torch.Tensor) -> torch.Tensor:
    """Signed INT4 ``[..., N, K]`` -> nibble int8 ``[..., N, K/2]`` (even = high)."""
    if codes.dim() < 2 or codes.shape[-1] % 2 != 0:
        raise ValueError(
            "slimquant INT4 nibble packing requires an even trailing dim, got "
            f"{tuple(codes.shape)}"
        )
    unsigned = codes.to(torch.uint8)
    even = unsigned[..., ::2]
    odd = unsigned[..., 1::2]
    return ((even << 4) | (odd & 0x0F)).contiguous().to(torch.int8)


@torch.no_grad()
def pack_slimquant_rtn(
    weight: torch.Tensor,
    bits: int,
    *,
    round_scale_bf16: bool = True,
    chunk_rows: int = 0,
    weight_dtype: str = "int8",
    weight_method: str = "rtn",
    ssz_step: int = 10,
    ssz_keep_codes: bool = False,
) -> dict[str, torch.Tensor]:
    """Quantise + pack one channel-wise weight into slimquant / FP8 artifacts.

    ``chunk_rows`` bounds the fp32 working set for wide tensors: a fused expert
    block is ``[E, out, in]`` (Qwen3.8: ``[512, 1280, 2560]`` = 1.7e9 elements,
    6.7 GiB in fp32), so rows are processed in slices and written into a
    preallocated output. ``0`` means "one pass".

    ``weight_dtype="fp8"`` emits ``float8_e4m3fn`` weights (``K`` unchanged) and
    ignores INT nibble packing; ``bits`` must be 8 in that mode.
    """
    dtype = str(weight_dtype or "int8").lower()
    method = str(weight_method or "rtn").lower()
    if method not in ("rtn", "ssz"):
        raise ValueError(f"unsupported weight_method={weight_method!r}; use rtn|ssz")
    if dtype == "fp8" and method == "ssz":
        raise ValueError("FP8 packing cannot use SSZ")
    if dtype == "fp8":
        if int(bits) != 8:
            raise ValueError(f"FP8 packing requires bits=8, got {bits}")
        return pack_fp8_rtn(
            weight, round_scale_bf16=round_scale_bf16, chunk_rows=chunk_rows
        )
    if bits not in (4, 8):
        raise ValueError(f"slimquant RTN supports 4/8-bit weights, got {bits}")
    rows, prefix = _as_rows(weight)
    n, k = rows.shape
    out_cols = k if bits == 8 else k // 2
    if bits == 4 and k % 2 != 0:
        raise ValueError(f"INT4 nibble packing requires an even K, got {k}")

    packed: Optional[torch.Tensor] = None
    scale: Optional[torch.Tensor] = None
    step = int(chunk_rows) if int(chunk_rows or 0) > 0 else n
    for start in range(0, n, step):
        end = min(start + step, n)
        quantize = ssz_channelwise if method == "ssz" else rtn_channelwise
        kwargs = {"round_scale_bf16": round_scale_bf16}
        if method == "ssz":
            kwargs["step"] = int(ssz_step)
            kwargs["keep_codes"] = ssz_keep_codes
        codes, chunk_scale = quantize(rows[start:end], bits, **kwargs)
        if bits == 4:
            codes = pack_int4_nibbles(codes)
        if packed is None:
            packed = torch.empty((n, out_cols), dtype=torch.int8, device=rows.device)
            scale = torch.empty((n, 1), dtype=torch.float32, device=rows.device)
        packed[start:end] = codes
        scale[start:end] = chunk_scale
        del codes, chunk_scale
    if bits == 4:
        scale = scale / 16.0
    return {
        "weight": packed.reshape(*prefix, out_cols),
        "weight_scale": scale.reshape(*prefix, 1),
    }


@torch.no_grad()
def dequant_slimquant(
    weight: torch.Tensor, weight_scale: torch.Tensor, bits: int
) -> torch.Tensor:
    """Debug/verification helper: reconstruct a BF16 weight from a slimquant pack."""
    scale = weight_scale.to(torch.float32)
    if bits == 8:
        codes = weight.to(torch.float32)
    else:
        u = weight.to(torch.uint8)
        high = (u >> 4).to(torch.int8)
        low = (u & 0x0F).to(torch.int8)
        # Reinterpret 4-bit two's complement.
        high = torch.where(high >= 8, high - 16, high).to(torch.float32)
        low = torch.where(low >= 8, low - 16, low).to(torch.float32)
        inter = torch.stack([high, low], dim=-1).reshape(*weight.shape[:-1], -1)
        return (inter * (scale * 16.0)).to(torch.bfloat16)
    return (codes * scale).to(torch.bfloat16)
