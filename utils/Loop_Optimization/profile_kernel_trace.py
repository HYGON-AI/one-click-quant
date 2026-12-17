#!/usr/bin/env python3
"""Import a rank-local PyTorch Chrome trace for GEMM call-count analysis."""

import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess

from .quant_agent import run, write_json


def profile(path, rank, start=None, end=None):
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    trace = json.loads(gzip.decompress(data) if data.startswith(b"\x1f\x8b") else data)
    recorded_rank = trace.get("distributedInfo", {}).get("rank")
    if recorded_rank is not None and recorded_rank != rank:
        raise ValueError(f"Trace rank {recorded_rank} does not match requested rank {rank}")
    if (start is None) != (end is None) or (start is not None and
            (not math.isfinite(start) or not math.isfinite(end) or start >= end)):
        raise ValueError("Specify both finite window bounds in microseconds, with start < end")
    if rank < 0:
        raise ValueError("rank must be nonnegative")

    operators = {}
    for event in trace["traceEvents"]:
        if event.get("cat") != "kernel" or event.get("ph") != "X":
            continue
        name, timestamp, duration = (event.get(key) for key in ("name", "ts", "dur"))
        if (not isinstance(name, str) or not name.strip() or
                any(type(value) not in (int, float) or not math.isfinite(value) for value in (timestamp, duration))
                or duration <= 0 or not math.isfinite(timestamp + duration)):
            raise ValueError(f"Invalid device kernel event in {path}")
        finish = timestamp + duration
        device = event.get("args", {}).get("device", event.get("pid"))
        if type(device) is not int or device < 0:
            raise ValueError(f"Missing device ID for kernel {name!r}")
        clipped = False
        if start is not None:
            if timestamp >= end or finish <= start:
                continue
            clipped = timestamp < start or finish > end
            duration = min(finish, end) - max(timestamp, start) if clipped else duration
        key = f"device={device}/{name}"
        if key not in operators:
            operators[key] = {"key": key, "name": name, "device": device, "calls": 0, "clipped_calls": 0,
                              "device_us": 0.0, "attribution_status": "unlinked",
                              "communication": bool(re.search(r"nccl|rccl", name, re.IGNORECASE))}
        row = operators[key]
        row["calls"] += 1
        row["clipped_calls"] += int(clipped)
        row["device_us"] += duration
    if not operators:
        raise ValueError("No kernel events in the trace window. Enable device activity in the PyTorch profiler.")
    rows = sorted(operators.values(), key=lambda row: (-row["device_us"], row["key"]))
    return {"time_unit": "microseconds", "invalid_device_events": 0, "trace": str(path.resolve()),
            "trace_sha256": digest, "window_us": [start, end], "ranks": {str(rank): {"operators": rows}}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True, help="PyTorch .json or .json.gz export for one rank")
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--start-us", type=float)
    parser.add_argument("--end-us", type=float)
    parser.add_argument("--capture", type=Path, help="Optional trusted command JSON that creates --trace")
    parser.add_argument("--out", type=Path, required=True, help="New profile JSON path")
    args = parser.parse_args()
    try:
        if args.out.exists() or args.out.is_symlink():
            raise ValueError(f"Output already exists: {args.out}")
        if args.capture:
            if args.trace.exists() or args.trace.is_symlink():
                raise ValueError(f"Capture trace already exists: {args.trace}")
            spec = json.loads(args.capture.read_text(encoding="utf-8"))
            run(spec, args.out.with_suffix(".capture.log"))
        write_json(args.out, profile(args.trace, args.rank, args.start_us, args.end_us))
    except (KeyError, TypeError, ValueError, OSError, subprocess.SubprocessError) as error:
        parser.exit(1, f"Trace profiling failed: {error}\n")


if __name__ == "__main__":
    main()
