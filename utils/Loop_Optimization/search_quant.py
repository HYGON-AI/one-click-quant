"""Resumable, budgeted expansion from an accepted checkpoint using a trusted local adapter."""
import fcntl
import hashlib
from collections import Counter
import importlib.util
import json
import math
from statistics import median
from pathlib import Path

from skills.scripts.report_humaneval_delta import MAX_DROP_PP_BY_MODE, load_reviews
from .runtime_inventory import observe_forward, runtime_groups
from .shortlist_hotspots import next_experiment
from .weight_inventory import inventory


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def save(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False))
    temp.replace(path)


def checkpoint_id(path):
    """Local immutable checkout identity. Detect shard replacement and in-place edits on resume."""
    base = Path(path).resolve(strict=True)
    index = base / "model.safetensors.index.json"
    if index.exists():
        paths = set(json.loads(index.read_text())["weight_map"].values())
        files = [base / name for name in sorted(paths)]
    else:
        files = sorted(base.glob("*.safetensors"))
    files += sorted(base.glob("*.json"))
    if not files or not any(f.suffix == ".safetensors" for f in files):
        raise ValueError(f"No checkpoint at {base}")
    records = []
    for f in files:
        stat = f.stat()
        records.append((str(f.relative_to(base)), stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns))
    return digest([str(base), records])


def finite(v):
    if type(v) not in (int, float) or not math.isfinite(v):
        raise ValueError(f"Expected finite metric, got {v!r}")
    return v


def required_screen(impacts):
    metrics = []
    if "main" in impacts:
        metrics.append("kl")
    if "draft" in impacts:
        metrics.extend(["acceptance", "accepted_per_verify", "throughput"])
    if not metrics or not set(impacts) <= {"main", "draft"}:
        raise ValueError("Establish main/draft impact before building")
    return metrics


def certify(result, candidate, spec, mode="extreme"):
    return acceptance(result, candidate, spec, mode)["accepted"]


def acceptance(result, candidate, spec, mode):
    if result.get("checkpoint_id") != checkpoint_id(candidate) or result.get("context") != spec["context"]:
        raise ValueError("Acceptance belongs to a different checkpoint or protocol")
    baseline, problems = load_reviews(str(spec["teacher_reviews"]))
    scores, other = load_reviews(str(result["reviews"]))
    if problems != other:
        raise ValueError("HumanEval problem metadata differs")
    passed, original = sum(scores.values()), sum(baseline.values())
    drop = original - passed
    allowed = MAX_DROP_PP_BY_MODE[mode]
    return dict(mode=mode, passed=passed, original_passed=original, total=len(scores),
                drop_pp=100 * drop / len(scores), limit_pp=allowed,
                accepted=(result["long_generation_ok"] is True and result["dispatch_ok"] is True
                          and drop * 100 <= allowed * len(scores)))



def screen(result, required, spec):
    if result["context"] != spec["context"] or result["dispatch_ok"] is not True:
        return False
    for metric in required:
        before, after = [finite(result[side][metric]) for side in ("baseline", "candidate")]
        if min(before, after) < 0 or (metric == "acceptance" and max(before, after) > 1):
            raise ValueError(f"Invalid {metric}")
        loss = after-before if metric == "kl" else before-after
        if loss > finite(spec["max_regression"][metric]):
            return False
    return True


def paired_probe(result, objective):
    """Compare the same cases, with model-workload weights and median repeated measurements."""
    if result["objective"] != objective:
        raise ValueError("Probe objective mismatch")
    if "cases" not in result:
        if not result.get("kernels") or not result.get("shapes"):
            raise ValueError("A supported probe requires dispatch and shape evidence")
        before, after = (finite(result[k]) for k in ("baseline", "candidate"))
        if min(before, after) <= 0:
            raise ValueError("Expected positive measurements")
        return before, after
    totals = [0.0, 0.0]
    if not result["cases"]:
        raise ValueError("No probe cases")
    for case in result["cases"]:
        weight = finite(case["weight"])
        if weight <= 0 or not case["shape"] or not case["kernels"]:
            raise ValueError("Missing probe case weight, shape or dispatch")
        for idx, side in enumerate(("baseline", "candidate")):
            values = [finite(x) for x in case[side]]
            if not values or min(values) <= 0:
                raise ValueError("Invalid probe samples")
            totals[idx] += weight * median(values)
    return totals


def candidates(groups, catalog, tensors, spec):
    items = []
    seen = set()
    for group_id, g in sorted(groups.items()):
        keys = g["keys"]
        if not keys or seen.intersection(keys) or len(keys) != len(set(keys)):
            raise ValueError(f"Overlapping physical groups: {group_id}")
        seen.update(keys)
        size = sum(tensors[k]["bytes"] for k in keys)
        status = g["status"]
        if set(keys).intersection(spec.get("protected_keys", [])):
            status = "protected"
        if status not in {"observed", "untriggered", "unmapped", "protected", "excluded"}:
            raise ValueError(f"Unknown group status {status}")
        if status in {"protected", "excluded"}:
            items.append(dict(group=group_id, status=status, reason=g.get("reason", status)))
            continue
        formats = {tensors[k]["dtype"] for k in keys}
        mixed = spec.get("explicit_mixed_routing") is True or bool(spec.get("routed_w4_failure_evidence"))
        routed_first = (g["operation"] == "routed_expert" and g.get("weight_bits") != 4
                        and not mixed)
        matches = [c for c in catalog if c["operation"] == g["operation"]
                   and c["device"] == spec["context"]["device"]
                   and formats <= set(c["source_dtypes"])
                   and (g["operation"] != "routed_expert" or mixed or (c.get("weight_bits") == 4 and c.get("activation_bits") == 8))]
        if status != "observed" or not matches or not g["impacts"]:
            items.append(dict(group=group_id, status="inspect", keys=keys, reason=status if status != "observed"
                              else "unknown dispatch, format or impact", priority=size))
            continue
        if len({c["id"] for c in matches}) != len(matches):
            raise ValueError(f"Ambiguous implementation identifiers for {group_id}")
        for c in matches:
            if c["id"] == g.get("current_implementation"):
                items.append(dict(group=group_id, impl=c["id"], status="current"))
                continue
            items.append(dict(group=group_id, impl=c["id"], status="probe", keys=keys, priority=size if spec["objective"]=="size" else g.get("weighted_us",0),
                              routed_first=routed_first, impacts=g["impacts"], operation=g["operation"]))
    if seen != set(tensors):
        raise ValueError("Discovery omitted checkpoint tensors; return unmapped groups explicitly")
    return items


def run_search(spec, output):
    output.mkdir(parents=True, exist_ok=True)
    with (output/"search.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _run(spec, output)


def _run(spec, output):
    if spec["objective"] not in ("size", "latency", "throughput"):
        raise ValueError("Expected size, latency or throughput objective")
    if not {"device", "engine", "workload", "template", "teacher", "tp"} <= spec["context"].keys():
        raise ValueError("Incomplete benchmark context")
    if any(type(spec["budget"][k]) is not int or spec["budget"][k]<0 for k in ("probes", "builds")):
        raise ValueError("Invalid budgets")
    if finite(spec["min_gain"]) < 0 or any(finite(v)<0 for v in spec["max_regression"].values()):
        raise ValueError("Thresholds must be nonnegative")
    entry = Path(spec["adapter"]).resolve(strict=True)
    module_spec = importlib.util.spec_from_file_location("quant_search_adapter", entry)
    adapter = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(adapter)
    start = str(Path(spec["checkpoint"]).resolve(strict=True))
    teacher_reviews_hash = hashlib.sha256(Path(spec["teacher_reviews"]).read_bytes()).hexdigest()
    teacher = checkpoint_id(spec["teacher_checkpoint"])
    if output.resolve().is_relative_to(Path(start)) or output.resolve().is_relative_to(Path(spec["teacher_checkpoint"]).resolve()):
        raise ValueError("Keep search output outside input checkpoints")
    failure = None
    if spec.get("routed_w4_failure_evidence"):
        failure = json.loads(Path(spec["routed_w4_failure_evidence"]).read_text())
        if (failure.get("context") != spec["context"] or failure.get("recipe") != "all_routed_w4a8"
                or failure.get("precision_ok") is not False or not failure.get("checkpoint_id")):
            raise ValueError("Mixed routed fallback requires a matched failed all-W4A8 measurement")
    if spec["context"]["teacher"] != teacher:
        raise ValueError("Context teacher must identify the original teacher checkpoint")
    identity = digest([spec, checkpoint_id(start), hashlib.sha256(entry.read_bytes()).hexdigest(),
                       teacher_reviews_hash, failure])
    path = output/"state.json"
    if path.exists():
        state = json.loads(path.read_text())
        if state["identity"] != identity:
            raise ValueError("Search identity changed; use a new output directory")
    else:
        state = dict(identity=identity, accepted=start, chain=[], probes=0, builds=0,
                     catalogues={}, history=[], artifacts={start:checkpoint_id(start)})
        save(path, state)

    def act(action, request):
        task = digest([identity, action, request])
        work = output/"tasks"/task
        work.mkdir(parents=True, exist_ok=True)
        result = work/"result.json"
        if action == "validate" and request["checkpoint"] == start and spec.get("reference_evidence"):
            prior = json.loads(Path(spec["reference_evidence"]).read_text())
            if prior.get("checkpoint_id") == request["checkpoint_id"] and prior.get("context") == spec["context"]:
                return prior
        if not result.exists():
            save(work/"request.json", dict(action=action, **request))
            try:
                if action == "discover" and hasattr(adapter, "load_workload"):
                    tensors = inventory(request["checkpoint"], details=True)["tensors"]
                    observations = []
                    for model, forward, impact, bindings in adapter.load_workload(request["checkpoint"], spec, work):
                        observations.append(observe_forward(model, forward, tensors, impact=impact, bindings=bindings))
                    groups = runtime_groups(tensors, observations)
                    response = (adapter.describe(groups, tensors, spec, work) if hasattr(adapter, "describe")
                                else dict(groups=groups, implementations=spec["implementations"]))
                else:
                    response = adapter.execute(action, request, spec, work)
                save(result, response)
            except Exception as error:
                save(work/"last_error.json", {"action":action, "error":str(error)})
                raise
        return json.loads(result.read_text())

    def qualify(model):
        return certify(act("validate", {"checkpoint":model, "checkpoint_id":checkpoint_id(model)}),
                       model, spec)

    if "reference_verified" not in state:
        if not qualify(start):
            raise ValueError("Input checkpoint has not passed the extreme acceptance gate")
        state["reference_verified"] = True
        save(path, state)
    if checkpoint_id(state["accepted"]) != state["artifacts"][state["accepted"]]:
        raise ValueError("Accepted rollback checkpoint changed")
    while True:
        base = state["chain"][-1] if state["chain"] else state["accepted"]
        if checkpoint_id(base) != state["artifacts"][base]:
            raise ValueError("Checkpoint changed since screening")
        if base not in state["catalogues"] and state["builds"] < spec["budget"]["builds"]:
            payload = inventory(base, details=True)
            discovered = act("discover", {"checkpoint":base})
            items = candidates(discovered["groups"], discovered["implementations"], payload["tensors"], spec)
            state["catalogues"][base] = items
        items = state["catalogues"].get(base, [])
        action, item = next_experiment(items, state, spec)
        if action == "stop":
            if state["chain"]:
                if qualify(base):
                    state["accepted"] = base
                    state["chain"].clear()
                    decision = "accepted"
                else:
                    state["chain"].pop()
                    decision = "rollback"
                state["history"].append(dict(action=decision, checkpoint=base))
                save(path, state)
                continue
            state["stop_reason"] = item
            save(path, state)
            save(output/"result.json", dict(checkpoint=base, reason=item, probes=state["probes"],
                                          builds=state["builds"], remaining=items,
                                          status_counts=dict(Counter(i["status"] for i in items)),
                                          discovery_complete=base in state["catalogues"]))
            return
        request = dict(checkpoint=base, group=item["group"], keys=item["keys"], baseline_id=state["artifacts"][base])
        if action == "inspect":
            evidence = act(action, request)
            # Rediscovery must preserve physical coverage and all protected keys.
            if evidence.get("groups") is not None:
                fresh = candidates(evidence["groups"], evidence["implementations"],
                                   inventory(base,details=True)["tensors"], spec)
                def token(i):
                    return i["group"], i.get("impl"), tuple(sorted(i.get("keys", []))), tuple(sorted(i.get("impacts", [])))
                prior = {token(i):i for i in items if i is not item and i["status"] not in ("inspect", "probe")}
                for i in fresh:
                    if i["group"]==item["group"] and i["status"]=="inspect":
                        i.update(status="unresolved",reason=evidence.get("reason","no new runtime evidence"))
                state["catalogues"][base] = [prior.get(token(i),i) for i in fresh]
            else:
                item.update(status="unresolved",reason=evidence["reason"])
            state["probes"] += 1
        elif action == "probe":
            request["implementation"] = item["impl"]
            result = act(action,request)
            if result.get("supported") is True:
                before, after = paired_probe(result, spec["objective"])
                gain = after-before if spec["objective"]=="throughput" else before-after
                item.update(status="ready" if gain>0 and gain>=spec["min_gain"] else "low_gain",gain=gain)
            else:
                item.update(status="unsupported",reason=result["reason"])
            state["probes"] += 1
        else:
            request.update(implementation=item["impl"],metrics=required_screen(item["impacts"]))
            built = act("build",request)
            candidate = str(Path(built["checkpoint"]).resolve(strict=True))
            if candidate in state["artifacts"] or checkpoint_id(base)!=state["artifacts"][base]:
                raise ValueError("Build must create a separate immutable candidate")
            cid = checkpoint_id(candidate)
            metrics = act("screen",dict(**request,candidate=candidate,candidate_id=cid))
            if checkpoint_id(base) != state["artifacts"][base] or checkpoint_id(candidate) != cid:
                raise ValueError("Checkpoint modified while screening")
            if metrics.get("baseline_id") != state["artifacts"][base] or metrics.get("candidate_id") != cid:
                raise ValueError("Screen does not identify the paired checkpoints")
            if spec["objective"]=="size":
                gain = inventory(base)["payload_bytes"]-inventory(candidate)["payload_bytes"]
            else:
                x,y = [finite(metrics[k][spec["objective"]]) for k in ("baseline","candidate")]
                gain = x-y if spec["objective"]=="latency" else y-x
            passed = screen(metrics,request["metrics"],spec) and gain>0 and gain>=spec["min_gain"]
            state["artifacts"][candidate] = cid
            item.update(status="screened" if passed else "rejected",candidate=candidate,actual_gain=gain)
            if passed:
                state["chain"].append(candidate)
            state["builds"] += 1
        state["history"].append(dict(action=action, outcome=item["status"], **request))
        save(path,state)
