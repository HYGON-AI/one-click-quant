# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Numerical acceptance gates, independent of checkpoint structural verification."""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch


@torch.no_grad()
def compare_outputs(reference, candidate, *, mask=None):
    if reference.shape != candidate.shape or not reference.numel():
        raise ValueError("quality comparison requires equal nonempty shapes")
    ref, out = reference.float(), candidate.float().to(reference.device)
    if mask is not None:
        if tuple(mask.shape) != tuple(ref.shape[:-1]):
            raise ValueError("quality mask must match the non-vocabulary dimensions")
        mask = mask.to(ref.device).bool()
        ref, out = ref[mask], out[mask]
    if not ref.numel() or not torch.isfinite(ref).all() or not torch.isfinite(out).all():
        raise ValueError("quality comparison contains empty or nonfinite outputs")
    error = out - ref
    ref_logp, out_logp = ref.log_softmax(-1), out.log_softmax(-1)
    return {
        "nrmse": (error.double().square().mean() / ref.double().square().mean().clamp(min=1e-24)).sqrt().item(),
        "max_abs": error.abs().max().item(),
        "kl": (ref_logp.exp() * (ref_logp - out_logp)).sum(-1).mean().clamp(min=0).item(),
        "top1_agreement": (ref.argmax(-1) == out.argmax(-1)).float().mean().item(),
        "positions": ref.numel() // ref.shape[-1],
    }


@dataclass
class QualityGate:
    max_nrmse: float
    max_kl: float | None = None
    min_top1: float | None = None

    def __post_init__(self):
        for value in (self.max_nrmse, self.max_kl):
            if value is not None and (not math.isfinite(value) or value < 0):
                raise ValueError("quality error thresholds must be finite and nonnegative")
        if self.min_top1 is not None and not 0 <= self.min_top1 <= 1:
            raise ValueError("min_top1 must be in [0, 1]")

    def check(self, metrics):
        if not all(math.isfinite(float(value)) for value in metrics.values()):
            raise ValueError("nonfinite quality metric")
        failed = []
        if metrics["nrmse"] > self.max_nrmse:
            failed.append("nrmse")
        if self.max_kl is not None and metrics["kl"] > self.max_kl:
            failed.append("kl")
        if self.min_top1 is not None and metrics["top1_agreement"] < self.min_top1:
            failed.append("top1_agreement")
        if failed:
            raise ValueError(f"quality gate failed: {', '.join(failed)}; metrics={metrics}")
        return metrics


@torch.no_grad()
def evaluate_models(reference, candidate, batches, *, gate=None, forward=None):
    """Compare full forwards, including custom multimodal or stateful forwards.

    Pass independent request/state objects through forward when evaluating KDA
    decode. Each gate applies per batch, so a bad batch cannot hide in an average.
    """
    modes = reference.training, candidate.training
    reference.eval()
    candidate.eval()
    results = []
    def run(model, batch):
        output = forward(model, batch) if forward else model(**batch)
        return output.logits if hasattr(output, "logits") else output
    try:
        for batch in batches:
            expected, actual = run(reference, batch), run(candidate, batch)
            mask = batch.get("attention_mask") if isinstance(batch, dict) else None
            if mask is not None and mask.shape != expected.shape[:-1]:
                mask = None
            metrics = compare_outputs(expected, actual, mask=mask)
            results.append(gate.check(metrics) if gate else metrics)
    finally:
        reference.train(modes[0])
        candidate.train(modes[1])
    if not results:
        raise ValueError("quality evaluation dataset is empty")
    return results


def main():
    """Gate cached reference/backend logits without assuming a model loader."""
    import argparse
    import json
    from pathlib import Path
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, help="torch.save logits Tensor")
    parser.add_argument("--candidate", required=True, help="torch.save backend logits Tensor")
    parser.add_argument("--mask", help="optional torch.save token mask")
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-nrmse", type=float, required=True)
    parser.add_argument("--max-kl", type=float)
    parser.add_argument("--min-top1", type=float)
    args = parser.parse_args()
    load = lambda path: torch.load(path, map_location="cpu", weights_only=True)
    metrics = compare_outputs(load(args.reference), load(args.candidate),
                              mask=load(args.mask) if args.mask else None)
    QualityGate(args.max_nrmse, args.max_kl, args.min_top1).check(metrics)
    Path(args.output).write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
