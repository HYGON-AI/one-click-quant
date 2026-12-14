#!/usr/bin/env python3
"""Select main-model experiments from the union of size and GEMM hotspots."""

import argparse
import json
import math
from math import fsum
from pathlib import Path


def shadow_prices(groups):
    """Normalise each group to volume share, time share and the W4->W8 shadow price.

    omega uses every group as denominator, protected and non-GEMM included, so a share
    always reads against the whole model. tau only sums the groups that carry attributed
    device time; unattributed groups stay out of the denominator instead of counting zero.
    """
    if not isinstance(groups, dict) or not groups:
        raise ValueError("Expected a mapping of disjoint physical groups")
    payload_total = sum(row["payload_bytes"] for row in groups.values())
    time_total = fsum(row["weighted_gemm_us"] for row in groups.values()
                      if row.get("weighted_gemm_us") is not None)
    if payload_total <= 0:
        raise ValueError("Expected a positive total payload")
    rows = []
    for name, row in sorted(groups.items()):
        omega = row["payload_bytes"] / payload_total
        measured_us = row.get("weighted_gemm_us")
        entry = {"group": name, "eligible": row["eligible"], "omega": omega,
                 "tau": (measured_us / time_total) if measured_us is not None and time_total > 0 else None}
        scores = row.get("proxy_scores")
        if scores is None:
            entry["lambda"] = None
            entry["lambda_status"] = "no_proxy_scores"
        else:
            if set(scores) != {"4", "8"}:
                raise ValueError(f"{name}: expected proxy scores keyed by '4' and '8'")
            if any(type(v) not in (int, float) or not math.isfinite(v) for v in scores.values()):
                raise ValueError(f"{name}: invalid proxy score")
            load = row.get("payload_bytes_by_bits")
            if load is None:
                bits_current = row.get("bits_current")
                if type(bits_current) is not int or bits_current <= 0:
                    raise ValueError(f"{name}: proxy scores need bits_current or payload_bytes_by_bits")
                ratio = {bits: bits / bits_current for bits in (4, 8)}
                entry["payload_model"] = "proportional"
            else:
                if set(load) != {"4", "8"} or "payload_bytes_current" not in row:
                    raise ValueError(f"{name}: payload_bytes_by_bits needs '4', '8' and payload_bytes_current")
                current = row["payload_bytes_current"]
                if type(current) is not int or current <= 0:
                    raise ValueError(f"{name}: expected positive payload_bytes_current")
                ratio = {bits: load[str(bits)] / current for bits in (4, 8)}
                entry["payload_model"] = "measured"
            delta_m = ratio[8] - ratio[4]
            if delta_m <= 0:
                raise ValueError(f"{name}: W8 must cost more payload than W4")
            entry["lambda"] = (scores["4"] - scores["8"]) / (omega * delta_m)
            entry["lambda_status"] = "ok"
        rho = row.get("rho")
        if rho is not None:
            if set(rho) != {"4", "8"} or any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0
                                             for v in rho.values()):
                raise ValueError(f"{name}: expected positive measured rho for '4' and '8'")
            # Doc 22 10.1: a W8 that is also slower than W4 is vetoed, however cheap its sensitivity.
            entry["veto_upgrade"] = rho["8"] > rho["4"]
        rows.append(entry)
    rows.sort(key=lambda entry: (entry["lambda"] is None, -(entry["lambda"] or 0.0), entry["group"]))
    return rows


def shortlist(groups, top, budget, objective):
    if top < 1 or budget < 0 or objective not in ("size", "latency"):
        raise ValueError("Expected a positive ranking depth, nonnegative budget and supported objective")
    if not isinstance(groups, dict) or not groups:
        raise ValueError("Expected a mapping of disjoint physical groups")
    eligible = []
    for name, row in groups.items():
        if type(row["payload_bytes"]) is not int or row["payload_bytes"] < 0 or type(row["eligible"]) is not bool:
            raise ValueError(f"{name}: expected actual tensor bytes and an eligibility decision")
        for key in ("weighted_gemm_us", "saved_bytes", "saved_us"):
            value = row.get(key)
            if value is not None and (type(value) not in (int, float) or not math.isfinite(value)):
                raise ValueError(f"{name}: invalid {key}")
        if row.get("weighted_gemm_us") is not None and row["weighted_gemm_us"] < 0:
            raise ValueError(f"{name}: negative baseline time")
        if row["eligible"]:
            eligible.append(name)

    def ranked(names, key):
        measured = (name for name in names if (groups[name].get(key) or 0) > 0)
        return sorted(measured, key=lambda name: (-groups[name][key], name))

    size = ranked(eligible, "payload_bytes")[:top]
    time = ranked(eligible, "weighted_gemm_us")[:top]
    hotspots = set(size) | set(time)
    gain = "saved_bytes" if objective == "size" else "saved_us"
    choices = ranked(hotspots, gain)[:budget]
    return {"size_hotspots": size, "time_hotspots": time, "selected": choices,
            "pending_gain_evidence": sorted(name for name in hotspots if groups[name].get(gain) is None),
            "shadow_prices": shadow_prices(groups)}


def next_experiment(items, state, spec):
    """Compare verified gains after inexpensive probes; preserve untaken tasks at stop."""
    if state["builds"] >= spec["budget"]["builds"]:
        return "stop", "build_budget_exhausted"
    # When resuming a mixed routed recipe, test the fixed routed W4 alternative first.
    first = [i for i in items if i.get("routed_first") and i["status"] in {"probe", "ready"}]
    if first and (any(i["status"] == "ready" for i in first) or state["probes"] < spec["budget"]["probes"]):
        items = first
    pending = [item for item in items if item["status"] in {"inspect", "probe"}]
    if pending and state["probes"] < spec["budget"]["probes"]:
        best = max(pending, key=lambda item: (item["priority"], item["status"]=="probe"))
        return best["status"], best
    ready = [item for item in items if item["status"] == "ready"]
    if ready:
        return "build", max(ready, key=lambda item: item["gain"])
    if pending:
        return "stop", "probe_budget_exhausted"
    if any(item["status"] == "low_gain" for item in items):
        return "stop", "remaining_gain_below_threshold"
    return "stop", "candidates_exhausted"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("groups", type=Path)
    parser.add_argument("--top", type=int, required=True)
    parser.add_argument("--budget", type=int, required=True)
    parser.add_argument("--objective", choices=("size", "latency"), required=True)
    args = parser.parse_args()
    print(json.dumps(shortlist(json.loads(args.groups.read_text()), args.top, args.budget, args.objective),
                     ensure_ascii=False, indent=2))
