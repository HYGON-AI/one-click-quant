#!/usr/bin/env python3
"""Refine an AutoQuantize plan using device profile counts and measured GEMM timings."""
import argparse
import copy
import hashlib
import json
import math
import statistics
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from .plan_to_scheme import exact_config_groups


def positive(value, label):
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"Expected positive {label}, got {value!r}")
    return value


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_profiles(config, root):
    result = {}
    hashes = set()
    for name, spec in config["windows"].items():
        path = root / spec["profile"]
        data = json.loads(path.read_bytes())
        fingerprint = sha(path)
        if fingerprint != spec["sha256"] or fingerprint in hashes:
            raise ValueError(f"{name}: stale or duplicate profile window")
        hashes.add(fingerprint)
        rank = data["ranks"][str(spec["rank"])]
        if data["time_unit"] != "microseconds" or data.get("invalid_device_events"):
            raise ValueError(f"{name}: expected valid device timings in microseconds")
        weight = positive(spec.get("weight", 1), "window weight")
        result[name] = ({op["key"]: op for op in rank["operators"]}, weight, fingerprint, spec["rank"])
    return result


def measure_bundle(bundle, profiles, consumed, physical, root, target, *, anchor_precision="original"):
    cases = bundle["cases"]
    times = {"original": 0.0, "4": 0.0, "8": 0.0}
    work = 0
    if not cases:
        raise ValueError("Empty measurement bundle")
    for case in cases:
        window, key = case["window"], case["key"]
        ops, weight, profile_hash, rank = profiles[window]
        op = ops[key]
        if (op["clipped_calls"] or op["communication"]
                or op.get("attribution_status") in ("ambiguous", "missing-entry")):
            raise ValueError(f"{window}/{key}: ambiguous or incomplete GEMM call")
        # A profiling key counts device events. Only charge one anchor per physical call.
        anchor = case["physical_callsite"]
        if not isinstance(anchor, str) or not anchor.strip() or (window, anchor) in physical:
            raise ValueError(f"{window}/{key}: missing or duplicated physical callsite/shape bucket")
        physical.add((window, anchor))
        mapping = root / case["mapping_log"]
        if not mapping.stat().st_size or sha(mapping) != case["mapping_sha256"]:
            raise ValueError(f"{window}/{key}: missing or stale physical call mapping")
        record = json.loads(mapping.read_bytes())[anchor]
        calls = record["calls"]
        if (record["profile_sha256"] != profile_hash or record["rank"] != rank
                or record["anchor_key"] != key or set(record["groups"]) != set(bundle["groups"])
                or record["events_per_call"] != 1 or not record["evidence"]):
            raise ValueError(f"{window}/{key}: expected one proven GEMM anchor per physical call")
        if op.get("attribution_status") != "matched" and record.get("independent_mapping") is not True:
            raise ValueError(f"{window}/{key}: correlate the callsite or verify an independent mapping")
        if type(calls) is not int or calls < 1:
            raise ValueError("Expected positive observed call count")
        consumed[window, key] = consumed.get((window, key), 0) + calls
        if consumed[window, key] > op["calls"]:
            raise ValueError(f"{window}/{key}: calls counted more than once")
        gemms = case["gemms"]
        if not gemms or any(len(shape) != 3 or any(type(d) is not int or d < 1 for d in shape)
                            for shape in gemms):
            raise ValueError("Provide positive rank-local [M,N,K] for each executed GEMM")
        work += weight * calls * sum(2 * math.prod(shape) for shape in gemms)
        path = root / case["bench"]
        if sha(path) != case["sha256"]:
            raise ValueError(f"{key}: benchmark evidence changed")
        bench = json.loads(path.read_bytes())
        if (bench["target"] != target or bench["device"] != target["hardware"] or bench["gemms"] != gemms
                or not case["layout_id"] or bench["layout_id"] != case["layout_id"]):
            raise ValueError(f"{key}: benchmark target, shape or layout mismatch")
        measurements = bench["measurements"]
        if str(anchor_precision) not in measurements or set(measurements) - {"original", "4", "8"}:
            raise ValueError("Expected reference precision and measured W4/W8 paths")
        seen_kernels = set()
        for precision, sample in measurements.items():
            compute = set(sample["compute_kernels"])
            if (not compute or not compute.issubset(sample["kernel"]) or seen_kernels & compute):
                raise ValueError(f"{key}/{precision}: GEMM precision dispatch not distinguishable")
            seen_kernels.update(compute)
            if not sample["kernel"] or len(sample["samples_us"]) < 2:
                raise ValueError(f"{key}/{precision}: missing timing or dispatch evidence")
            median = statistics.median(positive(t, "microseconds") for t in sample["samples_us"])
            if precision in times:
                times[precision] += weight * calls * median
        for precision in times.keys() - measurements.keys():
            del times[precision]
    return work, times


def solve(plan, config, root, objective, risk_limit):
    exact_config_groups(plan)
    if plan.get("_rank_local_scores"):
        raise ValueError("Use the merged global AutoQuantize plan")
    profiles = read_profiles(config, root)
    groups = {k: g for k, g in plan["groups"].items() if g["status"] == "searched"}
    bits = plan["module_bits"]
    params = plan["cost"]["weight_elements"]
    if sum(g["weight_elements"] for g in groups.values()) != params or params <= 0:
        raise ValueError("Group parameter inventory does not match plan")
    if any(any(bits[m] != g["selected_bits"] for m in g["module_names"]) for g in groups.values()):
        raise ValueError("Inconsistent AutoQuantize fusion group")
    for g in groups.values():
        if any(not math.isfinite(g["scores"][b]) or g["scores"][b] < 0 for b in ("4", "8")):
            raise ValueError("Invalid sensitivity score")
    baseline_risk = math.fsum(g["scores"][str(g["selected_bits"])] for g in groups.values())
    if risk_limit is None:
        risk_limit = baseline_risk
    if not math.isfinite(risk_limit) or risk_limit < 0:
        raise ValueError("Invalid sensitivity ceiling")
    uncertain = set(plan["coverage"]["uncertain_groups"])
    used, consumed, physical, rows = set(), {}, set(), []
    for bundle in config["bundles"]:
        names = bundle["groups"]
        if not names or len(names) != len(set(names)) or set(names) & used or set(names) - groups.keys():
            raise ValueError(f"Duplicate, excluded or unknown groups: {names}")
        used.update(names)
        work, times = measure_bundle(bundle, profiles, consumed, physical, root, config["target"])
        allowed = {b for b in (4, 8) if str(b) in times}
        for name in names:
            g = groups[name]
            allowed.intersection_update(g["allowed_bits"])
            if name in uncertain:
                allowed.intersection_update([g["selected_bits"]])
        if not allowed:
            raise ValueError(f"No common measured and permitted precision for {names}")
        rows.append({"groups": names, "flops": work, "us": times, "allowed": sorted(allowed),
                     "params": sum(groups[n]["weight_elements"] for n in names),
                     "risk": [math.fsum(groups[n]["scores"][b] for n in names) for b in ("4", "8")]})
    if not rows:
        raise ValueError("No measured groups")
    fixed = [g for k, g in groups.items() if k not in used]
    fixed_bits = sum(g["weight_elements"] * g["selected_bits"] for g in fixed)
    fixed_risk = math.fsum(g["scores"][str(g["selected_bits"])] for g in fixed)
    # x=0 chooses W4, x=1 W8. An unavailable endpoint has a fixed binary bound.
    bounds = Bounds([min(r["allowed"]) == 8 for r in rows], [8 in r["allowed"] for r in rows])
    latency = np.array([r["us"].get("8", 0) - r["us"].get("4", 0) for r in rows])
    size = np.array([4.0 * r["params"] for r in rows])
    flops = np.array([r["flops"] for r in rows])
    risk = np.array([hi - lo for lo, hi in (r["risk"] for r in rows)])
    constraints = []

    def cap(coeff, upper):
        scale = float(max(abs(coeff)))
        if scale:
            constraints.append(LinearConstraint(coeff / scale, -np.inf, upper / scale))
        elif upper < 0:
            raise ValueError("Infeasible constant budget constraint")

    cap(size, params * plan["effective_bits_target"] - fixed_bits - sum(r["params"] * 4 for r in rows))
    cap(risk, risk_limit - math.fsum([fixed_risk, *(r["risk"][0] for r in rows)]))
    priorities = [latency, flops] if objective == "latency" else [size, latency, flops]
    for index, coeff in enumerate(priorities):
        scale = float(max(abs(coeff))) or 1.0
        result = milp(coeff / scale, integrality=np.ones(len(rows)), bounds=bounds,
                      constraints=constraints, options={"mip_rel_gap": 0, "time_limit": 120})
        if not result.success:
            raise ValueError(f"GEMM integer program: {result.message}")
        x = np.rint(result.x).astype(int)
        if index + 1 < len(priorities):
            cap(coeff, float(coeff @ x))

    output = copy.deepcopy(plan)
    weighted_bits, total_risk = fixed_bits, fixed_risk
    for row, choice in zip(rows, x):
        bit = 4 + 4 * int(choice)
        if bit not in row["allowed"]:
            raise ValueError("Solver returned unsupported bit width")
        row["selected_bits"] = bit
        weighted_bits += row["params"] * bit
        total_risk += row["risk"][choice]
        for name in row["groups"]:
            group = output["groups"][name]
            group["selected_bits"] = bit
            output["module_bits"].update(dict.fromkeys(group["module_names"], bit))
    actual = weighted_bits / params
    if actual > plan["effective_bits_target"] + 1e-8 or total_risk > risk_limit + 1e-9 * max(total_risk, risk_limit):
        raise ValueError("Reconstructed solution exceeds the requested budget")
    output["cost"]["weight_payload_bytes"] = weighted_bits / 8
    output["actual_effective_bits"] = actual
    native_times = []
    for row in rows:
        native_bits = {groups[name]["selected_bits"] for name in row["groups"]}
        native_time = row["us"].get(str(next(iter(native_bits)))) if len(native_bits) == 1 else None
        row["native_us"] = native_time
        native_times.append(native_time)
    output["gemm_ilp"] = {"objective": objective, "target": config["target"],
                          "baseline_proxy": baseline_risk, "proxy_limit": risk_limit,
                          "selected_proxy": total_risk, "fixed_group_count": len(fixed),
                          "measured_native_us": sum(native_times) if None not in native_times else None,
                          "measured_original_us": sum(r["us"]["original"] for r in rows),
                          "measured_selected_us": sum(r["us"][str(r["selected_bits"])] for r in rows),
                          "bundles": rows}
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--measurements", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--objective", choices=("latency", "size"), default="latency")
    parser.add_argument("--max-proxy", type=float, help="Absolute AutoQuantize additive score ceiling")
    args = parser.parse_args()
    try:
        config = json.loads(args.measurements.read_bytes())
        if config["plan_sha256"] != sha(args.plan):
            raise ValueError("Measurements refer to a different plan")
        if any(not config["target"].get(k) for k in ("hardware", "engine", "driver", "tp", "workload")):
            raise ValueError("Missing target identity")
        output = solve(json.loads(args.plan.read_bytes()), config, args.measurements.parent,
                       args.objective, args.max_proxy)
        output["gemm_ilp"].update(plan_sha256=config["plan_sha256"], measurements_sha256=sha(args.measurements))
        payload = json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False)
        with args.out.open("x") as stream:
            stream.write(payload + "\n")
    except (ValueError, KeyError, OSError, TypeError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()
