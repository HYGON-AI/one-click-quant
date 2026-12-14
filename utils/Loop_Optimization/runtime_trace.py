"""Link annotated worker traces to checkpoint keys without model or kernel name rules."""
from collections import Counter, defaultdict
from contextlib import contextmanager
from functools import wraps
import gzip
import json
import math
from pathlib import Path

from .solve_gemm_bits import positive


@contextmanager
def loader_bindings(model):
    """Track synchronous, per-parameter weight_loader calls during a streamed load."""
    links, hooks = defaultdict(set), []
    active = None

    def stream(weights):
        nonlocal active
        for key, tensor in weights:
            active = key
            try:
                yield key, tensor
            finally:
                active = None

    def track(name, loader):
        @wraps(loader)
        def wrapped(*args, **kwargs):
            key = active
            result = loader(*args, **kwargs)
            if key is not None:
                links[name].add(key)
            return result
        return wrapped

    try:
        for name, parameter in model.named_parameters():
            loader = getattr(parameter, "weight_loader", None)
            if callable(loader):
                hook = track(name, loader)
                parameter.weight_loader = hook
                hooks.append((parameter, loader, hook))
        yield stream, links
    finally:
        for parameter, loader, hook in reversed(hooks):
            if getattr(parameter, "weight_loader", None) is hook:
                parameter.weight_loader = loader


def _read_events(path):
    path = Path(path)
    with (gzip.open if path.suffix == ".gz" else open)(path, "rt") as stream:
        return json.load(stream)["traceEvents"]


def correlate(events, prefix="OCQ/"):
    """Charge each device kernel once, to the innermost annotated launch on its CPU thread."""
    if not prefix:
        raise ValueError("Missing annotation namespace")
    timelines = defaultdict(list)
    calls, launches, kernels = [], {}, []
    for event in events:
        cat = event.get("cat")
        corr = event.get("args", {}).get("correlation")
        if cat == "kernel" and corr is not None:
            kernels.append((corr, event))
        elif cat == "user_annotation" and event["name"].startswith(prefix):
            call = dict(tag=event["name"][len(prefix):], kernels=[], durations=[])
            calls.append(call)
            start = event["ts"]
            end = start + positive(event["dur"], "annotation duration")
            timelines[event.get("pid"), event["tid"]].append((start, -end, call))
        elif cat in {"cuda_runtime", "cuda_driver", "hip_runtime", "hip_driver"} and corr is not None:
            timelines[event.get("pid"), event["tid"]].append((event["ts"], math.inf, corr))
    for timeline in timelines.values():
        stack = []
        for ts, marker, value in sorted(timeline, key=lambda row: row[:2]):
            while stack and stack[-1][0] <= ts:
                stack.pop()
            if marker != math.inf:
                if stack and -marker > stack[-1][0]:
                    raise ValueError("Overlapping trace annotations")
                stack.append((-marker, value))
            elif stack:
                owner = stack[-1][1]
                if launches.setdefault(value, owner) is not owner:
                    raise ValueError("Ambiguous kernel correlation")
    for corr, event in kernels:
        if corr in launches:
            call = launches[corr]
            call["kernels"].append(event["name"])
            call["durations"].append(positive(event["dur"], "device kernel duration"))
    for call in calls:
        call["us"] = math.fsum(call.pop("durations"))
    return calls


def trace_windows(workloads, tp, tensors):
    """Convert one annotated trace per rank into ordinary weighted profiler windows."""
    if type(tp) is not int or tp < 1:
        raise ValueError("Expected a positive TP size")
    for workload in workloads:
        name = workload["name"]
        ranks = workload["ranks"]
        impact = workload.get("impact", "main")
        if not name or impact not in {"main", "draft"} or set(ranks) != set(range(tp)):
            raise ValueError("Missing rank or invalid trace workload")
        weight = positive(workload["weight"], "workload weight") / tp
        expected = None
        for rank in range(tp):
            source = ranks[rank]
            calls = correlate(_read_events(source["trace"]), workload.get("prefix", "OCQ/"))
            if not calls:
                raise ValueError(f"No annotated calls for {name} rank {rank}")
            events, counts = [], Counter()
            for call in calls:
                meta = source["bindings"].get(call["tag"])
                if meta is None:
                    raise ValueError(f"Missing binding for {call['tag']} on rank {rank}")
                keys = meta["keys"]
                if not isinstance(keys, list) or set(keys) - tensors.keys():
                    raise ValueError("Unknown checkpoint key in launch binding")
                for field in ("operator", "module", "kind", "shapes", "strides", "device"):
                    if field not in meta:
                        raise ValueError(f"Missing trace metadata {field}")
                counts[tuple(sorted(keys)), meta["kind"], meta["module"]] += 1
                events.append(dict(meta, **call, rank=rank, timing="device"))
            if expected is not None and counts != expected:
                raise ValueError(f"Inconsistent TP call coverage for {name} rank {rank}")
            expected = counts
            yield dict(name=f"{name}/rank{rank}", weight=weight, impact=impact,
                       missing_parameters=source.get("missing_parameters", []), events=events)
