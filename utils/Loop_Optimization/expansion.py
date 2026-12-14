"""Turn calibrated, checkpoint-linked runtime hotspots into new MILP options."""
import math
from statistics import median

from .hotspots import profile_inventory
from .search_quant import save
from .solve_gemm_bits import positive
from .target_policy import check_original


def _probe_row(item, reply, target, identifier):
    if (reply.get("checkpoint_id") != identifier or reply.get("target") != target
            or reply.get("group") != item["group"]):
        raise ValueError("Operator probe identity mismatch")
    if reply.get("status") == "unsupported" and reply.get("reason"):
        return None
    if reply.get("dispatch_ok") is not True or reply.get("loadable") is not True:
        raise ValueError("Missing dispatch or loader evidence")
    data = reply["measurements"]
    if set(data) != {c["id"] for c in item["cases"]}:
        raise ValueError("Probe did not cover every workload and layout")
    reference = reply["reference"]
    if reference not in ("original", 4, 8):
        raise ValueError("Unexpected probe reference")
    choices = {str(b) for b in item["candidates"]} | {str(reference)}
    times = dict.fromkeys(choices, 0.)
    for case in item["cases"]:
        samples = data[case["id"]]
        if str(reference) not in samples or set(samples) - choices:
            raise ValueError("Missing reference or unsupported precision")
        used = set()
        for bit, sample in samples.items():
            compute = set(sample["compute_kernels"])
            if (not compute or compute & used or not compute <= set(sample["kernel"])
                    or len(sample["samples_us"]) < 2):
                raise ValueError("Indistinguishable dispatch or missing probe samples")
            used.update(compute)
            if bit in times:
                t = median(positive(x, "probe timing") for x in sample["samples_us"])
                times[bit] += case["weight"] * case["calls"] * t
        for bit in times.keys() - samples.keys():
            del times[bit]
    allowed = [b for b in item["candidates"] if str(b) in times]
    return dict(groups=[item["group"]], reference=reference, allowed=allowed, us=times,
                scheme=item["scheme"], retain_reference=True)


def _dispatch(reply):
    return {(case, bit): sorted(sample["compute_kernels"])
            for case, paths in reply["measurements"].items() for bit, sample in paths.items()}


def _confirm(task, action, request, initial, dispatch, decision, rounds, floor):
    """Confirm paired gains before a costly build. Never change the implementation mid-trial."""
    reference = initial["reference"]
    key = str(reference)
    observed = [initial["us"]]
    decision["replicates_us"] = observed
    for number in range(1, rounds + 1):
        reply = task(action, dict(request, confirmation_round=number))
        trial = _probe_row(request["hotspot"], reply, request["target"], request["checkpoint_id"])
        if trial is None:
            decision.update(action="adapt_backend", reason=reply["reason"])
            return None
        if trial["reference"] != reference:
            raise ValueError("Reference changed between confirmation rounds")
        if _dispatch(reply) != dispatch:
            decision.update(action="adapt_backend", reason="dispatch_changed_during_confirmation")
            return None
        observed.append(trial["us"])
    stable = [b for b in initial["allowed"] if b != reference and all(
        str(b) in row and row[key] - row[str(b)] > floor for row in observed)]
    if not stable:
        decision.update(action="unstable_gain")
        return None
    if reference != "original":
        stable.append(reference)
    times = {str(b): median(row[str(b)] for row in observed[1:]) for b in [reference, *stable]}
    decision.update(gain_us=times[key] - min(times.values()), confirmed_bits=stable)
    return dict(initial, allowed=stable, us=times)


def expand(adapter, task, spec, output, checkpoint, identifier, seed, profile, locked):
    context = spec["context"]
    target = {k:context[k] for k in ("hardware","engine","driver","workload","tp")}
    report, groups = profile_inventory(adapter, checkpoint, spec, output, resume=True)
    if report["checkpoint_id"] != identifier:
        raise ValueError("Reference changed during profiling")
    index = {r["name"]:r for r in groups}
    protected = set(spec.get("protected_groups", [])) | locked
    known = {g for row in seed for g in row["groups"]}
    if protected - (known | index.keys() | locked):
        raise ValueError("Unknown protected group")
    report.update(target=target)
    save(output/"hotspots.json", report)
    options = spec.get("expansion", {})
    limit = spec.get("budget", {}).get("probes", len(report["ranked"]))
    batch = options.get("batch", max(1, len(report["ranked"])))
    floor = options.get("min_gain_us", 0)
    if (type(limit) is not int or limit < 0 or type(batch) is not int or batch < 1
            or type(floor) not in (float, int) or not math.isfinite(floor) or floor < 0):
        raise ValueError("Invalid operator expansion budget")
    rounds = options.get("confirm_rounds", 0)
    if type(rounds) is not int or rounds < 0:
        raise ValueError("Expected nonnegative expansion.confirm_rounds")
    added, log = [], []
    probes = 0
    for item in report["ranked"]:
        name = item["group"]
        decision = dict(group=name, weighted_us=item["weighted_us"])
        log.append(decision)
        if name in locked:
            decision.update(action="fixed_original")
        elif name in known:
            decision.update(action="already_measured")
        elif item["blocked"]:
            decision.update(action="blocked", reasons=item["blocked"])
        elif probes >= limit:
            decision.update(action="pending_budget")
        else:
            probes += 1
            req = dict(checkpoint=str(checkpoint), checkpoint_id=identifier, target=target,
                       group=name, hotspot=item, profile_digest=report["profile_digest"])
            action = "probe_operator"
            reply = task(action, req)
            row = _probe_row(item, reply, target, identifier)
            if row is None and hasattr(adapter, "adapt_operator"):
                action = "adapt_operator"
                req = dict(req, reason=reply["reason"])
                reply = task(action, req)
                row = _probe_row(item, reply, target, identifier)
                decision["adaptation_attempted"] = True
            if row is None:
                decision.update(action="adapt_backend", reason=reply["reason"])
                continue
            if profile and row["reference"] == "original":
                check_original([name], {name: index[name]["dtypes"]})
            if len(row["us"]) == 1:
                decision.update(action="adapt_backend", reason="no_common_precision_for_all_shapes")
                continue
            gain = row["us"][str(row["reference"])] - min(row["us"].values())
            decision.update(gain_us=gain)
            if gain <= floor:
                decision.update(action="no_measured_gain")
            else:
                if rounds:
                    row = _confirm(task, action, req, row, _dispatch(reply), decision, rounds, floor)
                    if row is None:
                        continue
                added.append(row)
                decision.update(action="admit", wave=(len(added)-1)//batch+1)
    plan = dict(decisions=log, probes=probes, batch=batch, seed_count=len(seed),
                added=len(added), profile_digest=report["profile_digest"],
                unresolved_calls=len(report["unresolved"]), unobserved=len(report["unobserved"]),
                pending=[r for r in log if r["action"] in {"pending_budget", "adapt_backend"}])
    save(output/"expansion.json", plan)
    return seed + added, plan
