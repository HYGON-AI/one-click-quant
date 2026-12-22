# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Bounded real-input calibration, usable with full models or layer-wise runners.

The Python API accepts multimodal tensor dictionaries and model-specific state.
The CLI accepts local JSONL text/token samples and can collect every recipe stage.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch

from preprocess.transforms.absorb import match_include

_DEFAULT_MASK = object()


class ActivationCollector:
    def __init__(self, *, max_tokens=512, max_bytes=256 * 1024**2, seed=1234, include=None, fair_share=False):
        if ((max_tokens is not None and max_tokens < 0) or
                (max_bytes is not None and max_bytes < 0)):
            raise ValueError("calibration token and byte budgets must be nonnegative")
        # Zero/None means unbounded. A finite byte budget still protects an
        # online run when only max_tokens is left unbounded.
        self.max_tokens = None if max_tokens in (None, 0) else int(max_tokens)
        self.max_bytes = None if max_bytes in (None, 0) else int(max_bytes)
        self.seed = seed
        self.samples, self.priorities, self.statistics, self.generators = {}, {}, {}, {}
        self.handles = []
        self.mask = None
        self.expected = set()
        self.include = tuple(include) if include is not None else ("*",)
        self.fair_share, self.widths, self.quotas = fair_share, {}, {}

    def register(self, name, width):
        """Register functionally executed observers before plan_budget/forward."""
        if int(width) <= 0 or (name in self.widths and self.widths[name] != int(width)):
            raise ValueError(f"invalid or changing observation width for {name}")
        self.expected.add(name)
        self.widths[name] = int(width)

    def plan_budget(self):
        if not self.fair_share or not self.widths:
            return
        if self.quotas and set(self.quotas) != set(self.widths):
            raise ValueError("online observation targets changed between calibration batches")
        token_limit = self.max_tokens if self.max_tokens is not None else 2**63 - 1
        byte_limit = self.max_bytes if self.max_bytes is not None else 2**63 - 1
        tokens = min(token_limit, byte_limit // (4 * sum(self.widths.values())))
        if tokens < 1:
            raise ValueError("calibration byte budget cannot retain one sample per target; increase --calib-max-bytes")
        self.quotas = {name: tokens for name in self.widths}

    @torch.no_grad()
    def observe(self, name, value, *, mask=_DEFAULT_MASK):
        """Model-specific fused-expert runners may pass name::expert:E here."""
        value = value.detach().reshape(-1, value.shape[-1])
        mask = self.mask if mask is _DEFAULT_MASK else mask
        if mask is not None and mask.numel() == len(value):
            value = value[mask.reshape(-1).to(value.device).bool()]
        if not value.numel():
            return
        if self.fair_share and name not in self.quotas:
            raise ValueError(f"register observer width and plan its budget before observing {name}")
        width = value.shape[-1]
        stats = self.statistics.setdefault(name, {
            "count": 0, "abs_max": torch.zeros(width), "abs_sum": torch.zeros(width, dtype=torch.float64),
        })
        generator = self.generators.get(name)
        if generator is None:
            digest = int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], "little")
            generator = torch.Generator().manual_seed((self.seed + digest) % (2**63))
            self.generators[name] = generator
        for start in range(0, len(value), 1024):
            block = value[start:start + 1024].float().cpu()
            if not torch.isfinite(block).all():
                raise ValueError(f"nonfinite calibration input: {name}")
            stats["count"] += len(block)
            stats["abs_max"] = torch.maximum(stats["abs_max"], block.abs().amax(0))
            stats["abs_sum"] += block.double().abs().sum(0)
            old = self.samples.get(name, torch.empty(0, width))
            used = sum(t.numel() * t.element_size() for t in self.samples.values())
            remaining = (2**63 - 1 if self.max_bytes is None else self.max_bytes) - used
            token_limit = self.max_tokens if self.max_tokens is not None else 2**63 - 1
            capacity = min(token_limit, len(old) + max(0, remaining // (4 * width)))
            if self.fair_share:
                capacity = min(capacity, self.quotas[name])
            if not capacity:
                continue
            priorities = torch.cat([self.priorities.get(name, torch.empty(0)),
                                    torch.rand(len(block), generator=generator)])
            indices = priorities.topk(min(capacity, len(priorities)), largest=False).indices
            self.samples[name] = torch.cat([old, block])[indices]
            self.priorities[name] = priorities[indices]

    def attach(self, model, *, include=None, exclude=(), prefix="", mask_provider=None):
        if self.handles:
            raise RuntimeError("collector is already attached")
        include = self.include if include is None else include
        # Online AWQ can request thousands of exact expert names. Do not scan
        # and compile every name as a regex for every module (quadratic work).
        literal = {p for p in include if not p.startswith("re:") and
                   not any(c in p for c in "*?[]\\(){}|+^$")}
        patterns = [p for p in include if p not in literal]
        for name, module in model.named_modules():
            name = (prefix.rstrip(".") + "." + name).rstrip(".") if prefix else name
            if not isinstance(module, torch.nn.Linear):
                continue
            if (name in literal or (patterns and match_include(name, patterns))) and not match_include(name, exclude):
                self.register(name, module.in_features)
                def hook(_module, args, name=name):
                    if args and isinstance(args[0], torch.Tensor):
                        if mask_provider is None:
                            self.observe(name, args[0])
                        else:
                            self.observe(name, args[0], mask=mask_provider(name, args[0]))
                self.handles.append(module.register_forward_pre_hook(hook))
        return self

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()

    def cache(self, *, transforms=(), provenance=None, quant_specs=None):
        """Use collected inputs in-memory without an intermediate torch.save/load."""
        from preprocess.calib import ActivationCache
        statistics = {name: {"count": s["count"], "abs_max": s["abs_max"],
                             "abs_mean": (s["abs_sum"] / s["count"]).float()}
                      for name, s in self.statistics.items()}
        metadata = {"kind": "input_samples", "transforms": list(transforms),
                    "seed": self.seed, "max_tokens": self.max_tokens or 0,
                    "max_bytes": self.max_bytes or 0,
                    "counts": {n: s["count"] for n, s in self.statistics.items()},
                    "unretained_modules": sorted(set(statistics) - set(self.samples)),
                    "provenance": provenance or {}}
        if quant_specs is not None:
            from preprocess.quantization import specs_digest
            metadata["quant_specs_hash"] = specs_digest(quant_specs)
        return ActivationCache(self.samples, metadata=metadata, statistics=statistics)

    def coverage(self):
        return {name: {"tokens": self.statistics.get(name, {}).get("count", 0),
                       "retained": len(self.samples[name]) if name in self.samples else 0,
                       "capacity": self.quotas.get(name, self.max_tokens)}
                for name in sorted(self.expected | set(self.statistics))}

    def save(self, path, *, transforms=(), provenance=None, quant_specs=None):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        cache = self.cache(transforms=transforms, provenance=provenance, quant_specs=quant_specs)
        temp = path.with_name(path.name + ".tmp")
        torch.save({"format": "preprocess-activations-v1", "metadata": cache.metadata,
                    "samples": dict(cache), "statistics": cache.statistics}, temp)
        temp.replace(path)


@torch.no_grad()
def collect_inputs(model, batches, collector, *, include=("*",), exclude=(), forward=None, prefix=""):
    training = model.training
    model.eval()
    collector.attach(model, include=include, exclude=exclude, prefix=prefix)
    try:
        for batch in batches:
            collector.mask = batch.get("attention_mask") if isinstance(batch, dict) else None
            if forward is not None:
                forward(model, batch)
            elif isinstance(batch, dict):
                model(**batch)
            else:
                model(batch)
    finally:
        collector.close()
        collector.mask = None
        model.train(training)
    return collector


class LiveWeightStore:
    """WeightStore surface over a live floating model, without cloning its weights."""
    def __init__(self, model):
        self.tensors = dict(model.named_parameters())
        self.tensors.update(dict(model.named_buffers()))

    def names(self):
        return list(self.tensors)

    def has(self, key):
        return key in self.tensors

    def weight_key(self, module):
        return module + ".weight" if self.has(module + ".weight") else module if self.has(module) else None

    def get(self, key, device=None):
        value = self.tensors[key].detach()
        return value if device is None else value.to(device)

    @torch.no_grad()
    def set(self, key, value):
        destination = self.tensors[key]
        if value.shape != destination.shape:
            raise ValueError(f"shape mismatch for {key}")
        destination.copy_(value.to(destination))

    def maybe_spill(self, **_kwargs):
        return 0


@torch.no_grad()
def collect_stages(model, batches, recipe, adapter, output_dir, *, device="cpu",
                   quant_specs=None, max_tokens=512, max_bytes=256 * 1024**2,
                   config=None, forward=None, provenance=None, source_model=None):
    """Collect each pre-transform stage, then apply it to the live float model.

    Mutates the supplied model. Large-model callers can use collect_inputs on
    each resident block with their existing adapter's stateful forward instead.
    """
    from preprocess.calib import load_act_stats
    from preprocess.transforms import TRANSFORM_REGISTRY
    from preprocess.transforms.base import PreprocessContext

    batches = list(batches)
    if not batches:
        raise ValueError("calibration dataset is empty")
    store = LiveWeightStore(model)
    prior, records = [], []
    for transform in recipe.get("transforms", []):
        collector = ActivationCollector(max_tokens=max_tokens, max_bytes=max_bytes)
        collect_inputs(model, batches, collector, forward=forward)
        path = Path(output_dir) / (("+".join(prior) or "source") + ".pt")
        collector.save(path, transforms=prior, quant_specs=quant_specs, provenance=provenance)
        stage_recipe = {**recipe}
        if transform.startswith("flex_"):
            stage_recipe[transform] = {**recipe.get(transform, {}), "use_calib_acts": True}
        ctx = PreprocessContext(model_dir=str(source_model or ""), config=config or {}, recipe=stage_recipe,
                                device=torch.device(device), adapter=adapter,
                                act_stats=load_act_stats(path),
                                extras={"applied_transforms": list(prior), "current_transform": transform,
                                        "quality_records": records})
        if quant_specs is not None:
            ctx.extras["quant_specs"] = quant_specs
        TRANSFORM_REGISTRY[transform]().apply(store, ctx)
        prior.append(transform)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", required=True, help="local JSONL: text, messages or input_ids")
    parser.add_argument("--output", required=True, help="cache file, or stage directory with --recipe")
    parser.add_argument("--recipe", help="apply preprocessing and collect its exact successive stages")
    parser.add_argument("--quant-plan", help="JSON quant_specs from the fused dry-run or an equivalent plan")
    parser.add_argument("--source-model", help="original fused source checkpoint when collecting from a float staging copy")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", choices=["float32", "bfloat16", "float16"], default="bfloat16")
    parser.add_argument("--max-tokens", type=int, default=32768)
    parser.add_argument("--max-bytes", type=int, default=256 * 1024**2)
    parser.add_argument("--max-samples", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--include", action="append", default=None)
    parser.add_argument("--trust-remote-code", action="store_true")
    args = parser.parse_args()
    if min(args.max_samples, args.max_length) <= 0 or args.max_tokens < 0 or args.max_bytes < 0:
        raise ValueError("calibration sample and length must be positive, token/byte limits nonnegative")
    from preprocess.calib import checkpoint_fingerprint
    provenance = {"model": args.model, "data": args.data,
                  "source_fingerprint": checkpoint_fingerprint(args.source_model or args.model)}
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=args.trust_remote_code)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=getattr(torch, args.dtype),
                                               trust_remote_code=args.trust_remote_code).to(args.device).eval()
    batches = []
    with open(args.data, encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            sample = json.loads(line)
            if "input_ids" in sample:
                batch = {"input_ids": torch.tensor([sample["input_ids"][:args.max_length]])}
            else:
                text = sample.get("text")
                if text is None:
                    text = tokenizer.apply_chat_template(sample["messages"], tokenize=False)
                batch = tokenizer(text, return_tensors="pt", truncation=True, max_length=args.max_length)
            batches.append({k: v.to(args.device) for k, v in batch.items()})
            if len(batches) >= args.max_samples:
                break
    if not batches:
        raise ValueError("calibration dataset is empty")
    if args.recipe:
        import yaml
        from preprocess.adapters import get_adapter, resolve_adapter_name
        recipe = yaml.safe_load(Path(args.recipe).read_text())
        config = model.config.to_dict()
        specs = None
        if args.quant_plan:
            from preprocess.quantization import QuantSpec
            payload = json.loads(Path(args.quant_plan).read_text())
            specs = {n: QuantSpec(**spec) for n, spec in payload["quant_specs"].items()}
        collect_stages(model, batches, recipe, get_adapter(resolve_adapter_name(recipe, config)),
                       args.output, device=args.device, config=config,
                       max_tokens=args.max_tokens, max_bytes=args.max_bytes, quant_specs=specs,
                       provenance=provenance, source_model=args.source_model or args.model)
    else:
        collector = ActivationCollector(max_tokens=args.max_tokens, max_bytes=args.max_bytes)
        collect_inputs(model, batches, collector, include=args.include or ["*"])
        collector.save(args.output, provenance=provenance)


if __name__ == "__main__":
    main()
