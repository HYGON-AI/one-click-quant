# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Reusable stage orchestration; no model names and no RTN/GPTQ assumptions."""

from __future__ import annotations

import gc
import time
from contextlib import contextmanager

import torch

from preprocess.collect_acts import ActivationCollector
from preprocess.quality import QualityGate, compare_outputs
from .base import LayerBatch
from .distributed import coordinated


@contextmanager
def memory_stage(records, label, device):
    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    start = time.monotonic()
    try:
        yield
    finally:
        if cuda:
            torch.cuda.synchronize(device)
        records.append({"stage": label, "seconds": time.monotonic() - start,
                        "peak_allocated_bytes": torch.cuda.max_memory_allocated(device) if cuda else 0,
                        "peak_reserved_bytes": torch.cuda.max_memory_reserved(device) if cuda else 0})


class LayerReplay:
    """Rewindable full input stream, also usable by future statistics-based backends."""

    def __init__(self, layer, adapter, batches, prefix, device):
        self.layer, self.adapter, self.batches = layer, adapter, batches
        self.prefix, self.device = prefix, device

    @torch.no_grad()
    def run(self, collector=None):
        for index, saved in enumerate(self.batches):
            batch = coordinated("restore-input", lambda: saved.copy(self.device))
            try:
                if collector is not None:
                    coordinated("attach-observers", lambda: self.adapter.attach_observers(
                        self.layer, collector, self.prefix, batch))
                    coordinated("plan-observation-budget", collector.plan_budget)
                result = coordinated(f"forward:{index}", lambda: self.adapter.forward(self.layer, batch))
                if not isinstance(result, LayerBatch):
                    raise TypeError("model forward must return LayerBatch")
                yield coordinated("offload-output", lambda: result.copy("cpu"))
            finally:
                if collector is not None:
                    collector.close()
                batch = None


class OnlineCalibration:
    def __init__(self, adapter, backend, batches, *, device, max_tokens=512,
                 max_bytes=256 * 1024**2, seed=1234, max_nrmse=None):
        self.adapter, self.backend = adapter, backend
        self.device = torch.device(device)
        self.max_tokens, self.max_bytes, self.seed = max_tokens, max_bytes, seed
        if max_tokens < 0 or max_bytes < 0:
            raise ValueError("online calibration sample budgets must be nonnegative")
        self.gate = QualityGate(max_nrmse) if max_nrmse is not None else None
        self.batches = [b.copy("cpu") for b in batches]
        if not self.batches:
            raise ValueError("online calibration requires nonempty inputs")
        self.next_layer, self.records = 0, []

    @torch.no_grad()
    def process(self, index, weights, prefix, ctx, stages):
        if index != self.next_layer:
            raise ValueError(f"calibration expected layer {self.next_layer}, got {index}")
        record = {"layer": index, "memory": [], "coverage": [], "quality": [],
                  "replay": "floating QDQ simulation; not deployment kernels"}
        search_start = len(ctx.extras.get("quality_records", []))
        with memory_stage(record["memory"], "build", self.device):
            layer = coordinated("build-layer", lambda: self.adapter.build_layer(
                index, weights, prefix, self.device))
        nonfusion_handles = []

        def install_nonfusion_runtime_scale(graph, scales):
            """Install the inverse input scale required by a NonFusion graph.

            Offline checkpoint transforms cannot encode a runtime input divide.
            The online layer runner can, so it provides this sink to both Flex
            transforms and keeps the checkpoint/search math identical.
            """
            target_scales = scales.detach().to(self.device).float().reshape(-1)
            for target in graph.targets:
                prefix_name = prefix + "."
                if not target.startswith(prefix_name):
                    raise ValueError(f"NonFusion target {target} is outside layer prefix {prefix}")
                relative = target[len(prefix_name):]
                module = dict(layer.named_modules()).get(relative)
                if module is None:
                    raise ValueError(f"NonFusion runtime target not found: {relative}")

                def divide_input(_module, args, scale=target_scales):
                    if not args:
                        return args
                    x = args[0]
                    return (x / scale.to(device=x.device, dtype=x.dtype),) + tuple(args[1:])

                nonfusion_handles.append(module.register_forward_pre_hook(divide_input))

        ctx.extras.setdefault("nonfusion_scale_sink", install_nonfusion_runtime_scale)
        replay = LayerReplay(layer, self.adapter, self.batches, prefix, self.device)
        # CPU reference output only, never a second floating layer on the device.
        with memory_stage(record["memory"], "reference", self.device):
            reference = list(replay.run())
        for name, transform in stages:
            if name.startswith("flex_"):
                targets = coordinated("observation-targets", getattr(transform, "calibration_targets", lambda: None))
                collector = ActivationCollector(max_tokens=self.max_tokens, max_bytes=self.max_bytes,
                                                seed=self.seed, include=targets, fair_share=True)
                with memory_stage(record["memory"], "collect:" + name, self.device):
                    for _ in replay.run(collector):
                        pass
                digest = ctx.extras.get("quant_specs_hash")
                if digest is None:
                    from preprocess.quantization import specs_digest
                    digest = ctx.extras["quant_specs_hash"] = specs_digest(ctx.extras["quant_specs"])
                ctx.act_stats = collector.cache(transforms=ctx.extras["applied_transforms"])
                ctx.act_stats.metadata["quant_specs_hash"] = digest
                record["coverage"].append({"stage": name, "modules": collector.coverage()})
            with memory_stage(record["memory"], "transform:" + name, self.device):
                coordinated("transform:" + name, transform)
                coordinated("rebind-weights", lambda: self.adapter.bind(layer, weights, prefix))
            if name.startswith("flex_"):
                ctx.act_stats = {}
                del collector
            ctx.extras["applied_transforms"].append(name)
        with memory_stage(record["memory"], "quantizer-prepare", self.device):
            coordinated("backend-prepare", lambda: self.backend.prepare(layer, replay))
        outputs = []
        with memory_stage(record["memory"], "quantized-replay", self.device):
            with self.backend.execution(layer, prefix):
                for ref, out in zip(reference, replay.run()):
                    metrics = coordinated("quality", lambda: compare_outputs(ref.hidden, out.hidden, mask=out.mask))
                    if self.gate:
                        coordinated("quality-gate", lambda: self.gate.check(metrics))
                    record["quality"].append(metrics)
                    outputs.append(out)
        self.batches = outputs
        record["searches"] = list(ctx.extras.get("quality_records", [])[search_start:])
        self.next_layer += 1
        self.records.append(record)
        layer = replay = None
        del reference
        for handle in nonfusion_handles:
            handle.remove()
        # Instance-bound model methods (e.g. EP expert execution) form cycles.
        # Reclaim the executable graph before the writer releases store tensors.
        gc.collect()
        return record

    def state_dict(self):
        return {"version": 1, "next_layer": self.next_layer,
                "batches": [b.payload() for b in self.batches], "records": self.records}

    def load_state_dict(self, state):
        if state.get("version") != 1:
            raise ValueError("incompatible online calibration checkpoint")
        batches = [LayerBatch(**b).copy("cpu") for b in state["batches"]]
        if len(batches) != len(self.batches):
            raise ValueError("calibration checkpoint sample count changed")
        self.batches, self.next_layer, self.records = batches, state["next_layer"], state["records"]
