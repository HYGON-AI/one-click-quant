"""Replay ready-to-run implementations on the workload device, including conversion costs."""
from statistics import median
from time import perf_counter_ns


def measure(paths, device, repeats):
    import torch
    from torch.profiler import ProfilerActivity, profile
    if type(repeats) is not int or repeats < 2:
        raise ValueError("Need at least two timed replays")
    gpu = device.startswith("cuda")
    if not gpu and device != "cpu":
        raise ValueError("Supply backend evidence for this device")
    acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if gpu else [])
    results = {}
    with torch.inference_mode():
        for bit, (run, is_compute) in paths.items():
            for _ in range(3):
                run()
            if gpu:
                torch.cuda.synchronize(device)
            with profile(activities=acts) as prof:
                run()
            kind = torch.autograd.DeviceType.CUDA if gpu else torch.autograd.DeviceType.CPU
            kernels = sorted({e.name for e in prof.events() if e.device_type == kind})
            compute = [k for k in kernels if is_compute(k)]
            if not compute:
                raise ValueError(f"Expected compute kernel not observed for {bit}")
            samples = []
            if gpu:
                stream = torch.cuda.current_stream(device)
                pairs = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                         for _ in range(repeats)]
                for start, end in pairs:
                    start.record(stream)
                    run()
                    end.record(stream)
                stream.synchronize()
                samples = [start.elapsed_time(end)*1000 for start,end in pairs]
            else:
                for _ in range(repeats):
                    start = perf_counter_ns()
                    run()
                    samples.append((perf_counter_ns()-start)/1000)
            results[str(bit)] = dict(kernel=kernels, compute_kernels=compute,
                                     samples_us=samples, median_us=median(samples))
    return results


def probe(adapter, request, spec, work):
    """Use one backend factory per observed shape; missing implementations stay pending."""
    item = request["hotspot"]
    evidence = dict(checkpoint_id=request["checkpoint_id"], target=request["target"],
                    group=item["group"], measurements={})
    for case in item["cases"]:
        paths = adapter.operator_paths(request, case, spec, work)
        if not paths or not paths.get("loadable"):
            return dict(evidence, status="unsupported", reason=(paths or {}).get("reason", "missing_loader_or_kernel"))
        if "reference" in evidence and evidence["reference"] != paths["reference"]:
            raise ValueError("Reference switched between shapes")
        evidence["reference"] = paths["reference"]
        evidence["measurements"][case["id"]] = measure(
            paths["paths"], case["device"], spec.get("expansion", {}).get("repeats", 20))
    return dict(evidence, dispatch_ok=True, loadable=True)
