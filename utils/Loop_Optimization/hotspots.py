"""Attribute physical calls using parameter storage and nested profiler events."""
from collections import defaultdict
import math
from statistics import median

from .discovery import _owner
from .search_quant import digest
from .solve_gemm_bits import positive


_KIND = {"mm": "gemm", "addmm": "gemm", "linear": "gemm", "mv": "gemm",
         "bmm": "bmm", "baddbmm": "bmm", "embedding": "lookup", "index_select": "lookup"}


def _bindings(model, tensors, bindings):
    owners = defaultdict(set)
    missing = []
    names = set()
    for iterator in (model.named_parameters, model.named_buffers):
        for name, tensor in iterator(remove_duplicate=False):
            names.add(name)
            keys = bindings.get(name)
            if keys is None:
                if name in tensors:
                    keys = [name]
                else:
                    keys = [k for k, meta in tensors.items()
                            if (k.endswith("." + name) or name.endswith("." + k))
                            and list(tensor.shape) == meta["shape"]]
                    if len(keys) != 1:
                        keys = []
            if not isinstance(keys, (list, tuple)) or set(keys) - tensors.keys():
                raise ValueError(f"Invalid checkpoint binding for {name}")
            if not keys or tensor.is_meta or not tensor.numel():
                missing.append(name)
                continue
            ptr = tensor.untyped_storage().data_ptr()
            owners[tensor.device, ptr].update((k, name) for k in keys)
    if bindings.keys() - names:
        raise ValueError("Unknown runtime parameter in bindings")
    return owners, missing


def _kernels(event):
    yield from event.kernels
    for child in event.cpu_children:
        yield from _kernels(child)


def capture(model, run, tensors, *, name, weight=1, impact="main", bindings=None, kinds=None):
    """Trace one warmed-up, rank-local forward window. Never charge a CPU launch as GPU work."""
    import torch
    from torch.profiler import profile, record_function, ProfilerActivity
    from torch.utils._python_dispatch import TorchDispatchMode
    from torch.utils._pytree import tree_leaves

    if model.training or impact not in ("main", "draft") or not name:
        raise ValueError("Expected an eval model and named main/draft workload")
    owners, missing = _bindings(model, tensors, bindings or {})
    kinds = kinds or {}
    events, stack, handles = {}, [], []
    activities = [ProfilerActivity.CPU]
    if any(device.type == "cuda" for device, _ in owners):
        activities.append(ProfilerActivity.CUDA)

    class Observe(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            op = str(func)
            kind = kinds.get(op, _KIND.get(op.split(".")[1]) if op.startswith("aten.") else None)
            if any(ret.alias_info is not None for ret in func._schema.returns):
                return func(*args, **kwargs)
            inputs = [x for x in tree_leaves((args, kwargs)) if isinstance(x, torch.Tensor)]
            links = set()
            for x in inputs:
                if x.layout == torch.strided and not x.is_meta:
                    links.update(owners.get((x.device, x.untyped_storage().data_ptr()), ()))
            if not links and not kind:
                return func(*args, **kwargs)
            label = "ocq::" + str(len(events))
            events[label] = dict(operator=op, kind=kind or "unknown",
                                 module=stack[-1] if stack else "",
                                 keys=sorted({k for k, _ in links}),
                                 parameters=sorted({n for _, n in links}),
                                 shapes=[list(x.shape) for x in inputs],
                                 strides=[list(x.stride()) if x.layout == torch.strided else [] for x in inputs],
                                 dtypes=[str(x.dtype) for x in inputs],
                                 device=next((str(x.device) for x in inputs if x.device.type != "cpu"), "cpu"))
            with record_function(label):
                return func(*args, **kwargs)

    def pop_module(module, args, output):
        stack.pop()

    try:
        for path, layer in model.named_modules():
            handles.append(layer.register_forward_pre_hook(lambda m, a, p=path: stack.append(p)))
            handles.append(layer.register_forward_hook(pop_module))
        with torch.inference_mode(), profile(activities=activities) as trace, Observe():
            run()
    finally:
        for handle in handles:
            handle.remove()
    for e in trace.events():
        if e.name not in events or e.device_type != torch.autograd.DeviceType.CPU:
            continue
        record = events[e.name]
        if record["device"] == "cpu":
            record.update(us=sum(x.cpu_time_total for x in e.cpu_children),
                          kernels=[x.name for x in e.cpu_children], timing="cpu_operator")
        else:
            kernels = list(_kernels(e))
            record.update(us=sum(k.duration for k in kernels), kernels=[k.name for k in kernels],
                          timing="device")
    return dict(name=name, weight=positive(weight, "workload weight"), impact=impact,
                missing_parameters=missing, events=list(events.values()))


def rank_windows(windows, groups, protected=()):
    """Charge each physical call once. Sum weighted call counts times per-shape medians."""
    index = {g["name"]: g for g in groups}
    protected = set(protected)
    buckets, blocked = defaultdict(list), defaultdict(set)
    unknown, observed, windows_seen = [], set(), set()
    for window in windows:
        name = window["name"]
        if name in windows_seen:
            raise ValueError("Duplicate workload window")
        windows_seen.add(name)
        weight = positive(window["weight"], "workload weight")
        for event in window["events"]:
            names = sorted({_owner(k) for k in event["keys"]})
            observed.update(names)
            reason = None
            if not names:
                reason = "unbound_or_activation_only"
            elif len(names) != 1 or names[0] not in index:
                reason = "resolve_shared_or_fused"
            elif event["kind"] not in ("gemm", "bmm", "grouped_gemm", "lookup"):
                reason = "resolve_operator"
            elif not event.get("kernels") or not event.get("us"):
                reason = "missing_kernel_timing"
            if reason:
                unknown.append(dict(window=name, groups=names, reason=reason, **event))
                for group in names:
                    blocked[group].add(reason)
                continue
            group = names[0]
            identity = {k: v for k, v in event.items() if k != "us"}
            key = digest([name, identity])
            buckets[group, key, name, weight, window["impact"]].append(event)
    grouped = defaultdict(list)
    for (group, key, name, weight, impact), events in buckets.items():
        case = dict(events[0], id=key, window=name, weight=weight, impact=impact, calls=len(events))
        case["us"] = median(positive(e["us"], "per-call microseconds") for e in events)
        case["weighted_us"] = weight * len(events) * case["us"]
        grouped[group].append(case)
    ranked = []
    for group, cases in grouped.items():
        row = index[group]
        kinds = {c["kind"] for c in cases}
        scheme = row["scheme"]
        choices = [b for b in row["candidates"] if b in (4, 8)]
        if group in protected or row["protected"]:
            blocked[group].add(row.get("reason") or "user")
        if "lookup" in kinds:
            choices = [b for b in choices if b == 8]
            scheme = "row_int8" if len(kinds) == 1 else "row_int8+channel_w8a8"
        if not choices:
            blocked[group].add("no_precision")
        ranked.append(dict(group=group, cases=cases, scheme=scheme, candidates=choices,
                           weighted_us=math.fsum(c["weighted_us"] for c in cases),
                           blocked=sorted(blocked[group])))
    ranked.sort(key=lambda r: (-r["weighted_us"], r["group"]))
    return dict(ranked=ranked, unresolved=unknown, unobserved=sorted(index.keys()-observed),
                missing_parameters={w["name"]: w["missing_parameters"] for w in windows})


def profile_inventory(adapter, checkpoint, spec, output, *, resume=False):
    """Load a model via the adapter. Derive group roles from real consumers, even for unfamiliar keys."""
    import json
    from .discovery import discover
    from .search_quant import checkpoint_id, save
    from .weight_inventory import inventory
    tensors = inventory(checkpoint, details=True)["tensors"]
    path = output / "profile_windows.json"
    if resume and path.exists():
        windows = json.loads(path.read_text())
    else:
        if hasattr(adapter, "profile_traces"):
            from .runtime_trace import trace_windows
            windows = list(trace_windows(adapter.profile_traces(checkpoint, spec), spec["context"]["tp"], tensors))
        else:
            windows = [capture(tensors=tensors, **args) for args in adapter.profile_workloads(checkpoint, spec)]
        if not windows:
            raise ValueError("No representative workloads supplied")
        save(path, windows)
    sections = []
    for window in windows:
        section = {}
        for event in window["events"]:
            for key in event["keys"]:
                section.setdefault(key, {"impact":window["impact"], "ops":{}})["ops"][event["operator"]] = {}
        sections.append(section)
    groups = discover(checkpoint, runtime=sections)["groups"]
    result = rank_windows(windows, groups, spec.get("protected_groups", []))
    result.update(checkpoint_id=checkpoint_id(checkpoint), profile_digest=digest(windows))
    return result, groups


def main():
    import argparse
    import importlib.util
    import json
    from pathlib import Path
    from .search_quant import save
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    spec = json.loads(args.spec.read_text())
    checkpoint = Path(spec["checkpoint"]).resolve(strict=True)
    if args.out.resolve().is_relative_to(checkpoint):
        parser.error("Profile output must be outside the model directory")
    args.out.mkdir(parents=True, exist_ok=False)
    module = importlib.util.spec_from_file_location("profile_adapter", spec["adapter"])
    adapter = importlib.util.module_from_spec(module)
    module.loader.exec_module(adapter)
    result, groups = profile_inventory(adapter, checkpoint, spec, args.out)
    save(args.out / "hotspots.json", result)
    save(args.out / "observed_groups.json", groups)
    print(f"{len(result['ranked'])} ranked groups, {len(result['unresolved'])} unresolved calls")


if __name__ == "__main__":
    main()
