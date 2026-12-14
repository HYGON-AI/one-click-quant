"""Search faster assignments with adaptive sensitivity limits and HumanEval acceptance."""
import argparse
import fcntl
import importlib.util
import json
import math
from pathlib import Path

from .target_policy import check_manifest, target_profile
from .gradient import calibrate_gradient, score_chunks
from .plan_to_scheme import _groups_from_bits
from .search_quant import acceptance, checkpoint_id, digest, finite, save


def run_search(spec, output):
    output = Path(output).resolve()
    teacher = Path(spec["teacher_checkpoint"]).resolve(strict=True)
    if output.is_relative_to(teacher) or ("checkpoint" in spec and output.is_relative_to(Path(spec["checkpoint"]).resolve())):
        raise ValueError("Keep loop output outside both checkpoints")
    output.mkdir(parents=True, exist_ok=True)
    with (output / "search.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _run(spec, output, teacher)


def _run(spec, output, teacher):
    from .operator_plan import fastest, measured_groups, time_us
    from .saturation import calibrate, cost_limit
    from .solve_gemm_bits import sha

    if spec.get("objective", "operator_latency") != "operator_latency":
        raise ValueError("Expected operator_latency")
    budget = spec.get("budget", {}).get("builds", 3)
    if type(budget) is not int or budget < 0:
        raise ValueError("Expected a nonnegative build budget")
    context = spec["context"]
    profile = target_profile(spec.get("target_device"),hardware=context.get("hardware"))
    if profile:
        spec = dict(spec, **profile)
    teacher_id = checkpoint_id(teacher)
    if context["teacher"] != teacher_id or not context.get("template"):
        raise ValueError("Missing template or mismatched teacher")
    adapter_path = Path(spec["adapter"]).resolve(strict=True)
    module = importlib.util.spec_from_file_location("operator_adapter", adapter_path)
    adapter = importlib.util.module_from_spec(module)
    module.loader.exec_module(adapter)

    can_profile = hasattr(adapter, "profile_workloads") or hasattr(adapter, "profile_traces")
    auto = spec.get("auto_expand", can_profile)

    def task(action, request):
        work = output / "tasks" / digest([inputs, action, request] if auto else [action, request])
        work.mkdir(parents=True, exist_ok=True)
        result = work / "result.json"
        if not result.exists():
            save(work / "request.json", dict(action=action, **request))
            try:
                if action == "probe_operator" and hasattr(adapter, "operator_paths"):
                    from .operator_probe import probe
                    value = probe(adapter, request, spec, work)
                elif action == "adapt_operator":
                    value = adapter.adapt_operator(request, spec, work)
                else:
                    value = adapter.execute(action, request, spec, work)
            except Exception as error:
                save(work / "last_error.json", {"action": action, "error": str(error)})
                raise
            save(result, value)
        return json.loads(result.read_text())

    inputs = digest(["expanded-v2" if auto else "adaptive-v1", spec, teacher_id, sha(adapter_path), sha(Path(spec["teacher_reviews"]))])
    state_file = output / "state.json"
    if state_file.exists() and json.loads(state_file.read_text())["inputs"] != inputs:
        raise ValueError("Inputs changed; use a new output directory")
    if "checkpoint" not in spec:
        request = {"teacher_checkpoint": str(teacher), "teacher_id": teacher_id, "inputs": inputs}
        reference = task("bootstrap", request)
        spec = dict(spec, checkpoint=reference["checkpoint"])
    start = Path(spec["checkpoint"]).resolve(strict=True)
    if output.is_relative_to(start):
        raise ValueError("Keep output outside the reference")
    reference_id = checkpoint_id(start)
    identity = digest([inputs, str(start), reference_id])
    if state_file.exists():
        state = json.loads(state_file.read_text())
        if state["identity"] != identity:
            raise ValueError("Inputs changed; use a new output directory")
    else:
        state = {"inputs": inputs, "identity": identity, "history": []}
        save(state_file, state)

    def validate(path, identifier, mode):
        request = {"checkpoint": str(path), "checkpoint_id": identifier, "mode": mode}
        evidence = task("validate", request)
        if checkpoint_id(path) != identifier:
            raise ValueError("Checkpoint changed during validation")
        return acceptance(evidence, path, spec, mode)

    state["reference_review"] = validate(start, reference_id, "standard")
    if not state["reference_review"]["accepted"]:
        raise ValueError("First establish an accepted reference using the original teacher")
    measurements = spec.get("measurements")
    if auto and spec.get("method", "gradient") != "gradient":
        raise ValueError("Auto expansion requires gradient calibration")
    if not auto and not measurements:
        measurements = task("prepare", {"checkpoint": str(start), "checkpoint_id": reference_id})["measurements"]
    target = {k: context[k] for k in ("hardware", "driver", "engine", "tp", "workload")}
    config, rows, fingerprint = {}, [], None
    protected = set(spec.get("protected_groups", []))
    if measurements:
        manifest = Path(measurements).resolve(strict=True)
        config = json.loads(manifest.read_text())
        if config["checkpoint_id"] != reference_id or any(
            config["target"][k] != v for k, v in target.items()
        ):
            raise ValueError("Measurements belong to a different reference or workload")
        target = config["target"]
        check_manifest(config, profile)
        seed_names = {g for b in config["bundles"] for g in b["groups"]}
        rows = measured_groups(config, manifest.parent, protected & seed_names if auto else protected)
        fingerprint = sha(manifest)
    expansion = None
    if auto:
        from .expansion import expand
        if not can_profile:
            raise ValueError("Adapter needs profile_workloads or profile_traces for automatic expansion")
        locked = set(config.get("fixed_original", []))
        rows, expansion = expand(adapter, task, spec, output, start, reference_id, rows, profile, locked)
        fingerprint = digest([fingerprint, expansion, rows])
        state["expansion"] = expansion
        state.setdefault("waves", [])
    if state.setdefault("measurements_sha256", fingerprint) != fingerprint:
        raise ValueError("Measurement manifest changed")
    save(state_file, state)
    reference = [row["reference"] for row in rows]
    baseline = time_us(rows, reference)

    def best():
        accepted = [item for item in state["history"] if item["verdict"] == "accepted"]
        return min(accepted, key=lambda item: item["recipe"]["weighted_us"], default=None)

    def finish(reason):
        winner = best()
        checkpoint = Path(winner["checkpoint"]) if winner else start
        recipe = winner["recipe"] if winner else None
        if winner and checkpoint_id(checkpoint) != winner["checkpoint_id"]:
            raise ValueError("Selected checkpoint changed")
        if checkpoint_id(start) != reference_id or checkpoint_id(teacher) != teacher_id:
            raise ValueError("Reference or teacher modified by the adapter")
        result = {"method": state.get("method"), "checkpoint": str(checkpoint), "checkpoint_id": checkpoint_id(checkpoint),
                  "reason": reason, "reference_weighted_us": baseline,
                  "review": winner["review"] if winner else state["reference_review"],
                  "weighted_us": recipe["weighted_us"] if recipe else baseline,
                  "recipe": recipe, "groups": rows, "builds": len(state["history"]),
                  "fixed_original": config.get("fixed_original", []), "target": target}
        if expansion is not None:
            result.update(expansion=expansion, waves=state["waves"],
                          scope="measured_groups_only")
        if profile:
            result.update(profile)
        save(output / "result.json", result)
        return result

    if not budget or not any(row["allowed"] for row in rows):
        return finish("build_budget_exhausted" if not budget else "no_supported_groups")
    method = spec.get("method", "gradient")
    if method not in ("aumann_shapley", "gradient"):
        raise ValueError("Unknown sensitivity method")
    score_path = output / (method + ".json")
    if not score_path.exists():
        if method == "gradient":
            if hasattr(adapter, "gradient_chunks"):
                scores = score_chunks(adapter.gradient_chunks(rows, spec, output), rows)
            else:
                scores = calibrate_gradient(*adapter.gradient_calibration(rows, spec, output), rows)
        else:
            forward, batches = adapter.calibration(rows, spec, output)
            scores = calibrate(forward, batches, reference, [row["allowed"] for row in rows],
                               nodes=spec.get("path_nodes", 2))
            del forward, batches
        save(score_path, scores)
    scores = json.loads(score_path.read_text())
    score_hash = sha(score_path)
    if state.setdefault("scores_sha256", score_hash) != score_hash:
        raise ValueError("Calibration changed; use a new output directory")
    gradient = method == "gradient"
    if (gradient and "epsilon" in spec) or (not gradient and "max_proxy" in spec):
        raise ValueError("Gradient proxy and predicted KL use different units")
    key = "max_proxy" if gradient else "epsilon"
    explicit = finite(spec[key]) if key in spec else None
    max_kl = finite(spec["max_kl"]) if "max_kl" in spec else None
    if any(value is not None and value < 0 for value in (explicit, max_kl)):
        raise ValueError("Negative screening limit")
    if gradient:
        reference_score = math.fsum(cost[str(bit)] for cost, bit in zip(scores["costs"], reference, strict=True)
                                    if bit != "original" and str(bit) in cost)
        upper = math.inf if explicit is None else explicit
    else:
        reference_score = finite(scores["reference_kl"])
        upper = scores["c"] if explicit is None else explicit
        cost_limit(scores["c"], upper)
    metric = "gradient_proxy" if gradient else "predicted_kl"
    state.update(method=method, reference_score=reference_score, score_metric=metric)
    save(state_file, state)
    if (output / "result.json").exists():
        result = json.loads((output / "result.json").read_text())
        if checkpoint_id(result["checkpoint"]) != result["checkpoint_id"]:
            raise ValueError("Saved winner changed")
        return result

    excluded = [entry["recipe"]["bits"] for entry in state["history"]]
    while len(excluded) < budget:
        winner = best()
        incumbent = winner["recipe"]["weighted_us"] if winner else baseline
        # Always check the unrestricted frontier. A failed configuration is not
        # evidence that every configuration with a larger proxy would fail.
        active_rows = rows
        if expansion:
            # Each new group is costed at its reference until admitted. All waves
            # therefore have the same denominator and the same exclusion vectors.
            active = state.get("active", expansion["seed_count"])
            if not active:
                active = min(len(rows), expansion["batch"])
            if len(excluded) + 1 == budget:
                active = len(rows)
            active_rows = [row if i < active else dict(row, allowed=[row["reference"]])
                           for i, row in enumerate(rows)]
            state["active"] = active
        frontier = fastest(active_rows, scores, upper, excluded)
        if expansion:
            state["waves"].append(dict(active=active, builds=len(excluded), incumbent_us=incumbent,
                                       fastest_us=None if not frontier else frontier["weighted_us"]))
            save(state_file, state)
        if frontier is None or frontier["weighted_us"] >= incumbent:
            if expansion and active < len(rows):
                state["active"] = min(len(rows), active + expansion["batch"])
                continue
            return finish("no_more_feasible_recipes" if frontier is None else "no_faster_recipe")
        limit = frontier[metric]
        if explicit is None and len(excluded) + 1 < budget:
            anchor = winner["recipe"][metric] if winner else reference_score
            previous = state["history"][-1] if excluded else None
            if previous and previous["verdict"] != "accepted":
                limit = min(limit, (anchor + previous["recipe"][metric]) / 2)
            elif not previous and anchor < limit:
                limit = (anchor + limit) / 2
        recipe = frontier
        if limit < frontier[metric]:
            trial = fastest(active_rows, scores, limit, excluded)
            if trial is not None and trial["weighted_us"] < incumbent:
                recipe = trial
            else:
                limit = frontier[metric]
        targets = {k: v for k, v in recipe["assignment"].items() if v != "original"}
        special = {g:row["scheme"] for row in rows if row.get("scheme", "").startswith("row_int8")
                   for g in row["groups"] if g in targets}
        request = {"checkpoint": str(start), "checkpoint_id": reference_id,
                   "config_groups": _groups_from_bits({g:b for g,b in targets.items() if g not in special}),
                   "assignment": recipe["assignment"], "measurements_sha256": fingerprint}
        if expansion:
            request["special_schemes"] = special
        built = task("build", request)
        candidate = Path(built["checkpoint"]).resolve(strict=True)
        if candidate in (teacher, start) or any(str(candidate) == item["checkpoint"] for item in state["history"]):
            raise ValueError("Use a separate immutable checkpoint for each candidate")
        candidate_id = checkpoint_id(candidate)
        if checkpoint_id(start) != reference_id or checkpoint_id(teacher) != teacher_id:
            raise ValueError("Build modified the reference or teacher")
        check = task("screen", dict(request, candidate=str(candidate), candidate_id=candidate_id))
        if (check["checkpoint_id"] != candidate_id or check["context"] != context
                or check["assignment"] != recipe["assignment"] or checkpoint_id(candidate) != candidate_id):
            raise ValueError("Screen evidence does not match packed recipe or context")
        actual_kl = finite(check["kl"])
        if actual_kl < 0:
            raise ValueError("Expected a nonnegative mean per-token KL")
        review = None
        if not (check["dispatch_ok"] is True and check["artifact_ok"] is True):
            verdict = "invalid_dispatch_or_artifact"
        elif check.get("long_generation_ok", True) is not True:
            verdict = "long_generation_failed"
        elif max_kl is not None and actual_kl > max_kl:
            verdict = "kl_exceeded"
        else:
            review = validate(candidate, candidate_id, "extreme")
            verdict = "accepted" if review["accepted"] else "validation_failed"
        entry = {"checkpoint_id": candidate_id, "recipe": recipe, "checkpoint": str(candidate),
                 "kl": actual_kl, "verdict": verdict, "review": review,
                 "search_limit": limit, "frontier_us": frontier["weighted_us"]}
        state["history"].append(entry)
        save(state_file, state)
        if verdict == "accepted" and recipe["weighted_us"] <= frontier["weighted_us"]:
            if expansion and active < len(rows):
                state["active"] = min(len(rows), active + expansion["batch"])
            else:
                return finish("fastest_accepted")
        excluded.append(recipe["bits"])
    return finish("build_budget_exhausted")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        run_search(json.loads(args.spec.read_text()), args.out)
    except (ValueError, KeyError, TypeError, OSError, ImportError) as exc:
        parser.exit(1, f"Loop optimization failed: {exc}\n")
    print(args.out / "result.json")
