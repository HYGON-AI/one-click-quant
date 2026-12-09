#!/usr/bin/env python3
"""Time already implemented HCU serving operators for one physical GEMM case."""
import argparse
import importlib
import json
import math
import re
from pathlib import Path


def measure(torch, call, expected, warmup, repeats):
    for _ in range(warmup):
        call()
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                            torch.profiler.ProfilerActivity.CUDA]) as trace:
        call()
        torch.cuda.synchronize()
    kernels = sorted({event.name for event in trace.events() if event.device_type.name in ("CUDA", "HIP")})
    if not expected or not all(any(re.search(pattern, k) for k in kernels) for pattern in expected):
        raise ValueError(f"Required dispatch {expected} missing in {kernels}")
    times = []
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for _ in range(repeats):
        start.record()
        call()
        end.record()
        end.synchronize()
        us = start.elapsed_time(end) * 1000
        if not math.isfinite(us) or us <= 0:
            raise ValueError("Invalid device event time")
        times.append(us)
    return {"kernel": kernels, "compute_kernels": [k for k in kernels if re.search(expected[0], k)],
            "samples_us": times}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, required=True)
    parser.add_argument("--adapter", required=True, help="Importable module:factory(case, precision) -> callable")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=15)
    args = parser.parse_args()
    if args.warmup < 1 or args.repeats < 2:
        parser.error("Need warmup and repeated device timings")
    import torch

    if not torch.cuda.is_available() or not torch.version.hip:
        parser.error("Run in the target ROCm/DTK PyTorch environment")
    module, attr = args.adapter.split(":")
    factory = getattr(importlib.import_module(module), attr)
    case = json.loads(args.case.read_bytes())
    device = torch.cuda.get_device_name()
    if device != case["target"]["hardware"]:
        parser.error(f"Expected target.hardware to match actual device {device!r}")
    expected = case["expected_kernels"]
    if "original" not in expected or not set(expected) <= {"original", "4", "8"}:
        parser.error("Declare original and supported W4/W8 dispatch signatures")
    results = {}
    with torch.inference_mode():
        for precision, patterns in expected.items():
            if not isinstance(patterns, list) or not all(isinstance(p, str) and p for p in patterns):
                parser.error("Use a list of kernel patterns per precision")
            op = factory(case, precision)
            results[precision] = measure(torch, op, patterns, args.warmup, args.repeats)
            del op
    result = {"target": case["target"], "gemms": case["gemms"], "layout_id": case["layout_id"],
              "device": device, "torch": str(torch.__version__),
              "adapter": args.adapter, "measurements": results}
    with args.out.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
