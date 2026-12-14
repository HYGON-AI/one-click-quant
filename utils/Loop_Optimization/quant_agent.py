#!/usr/bin/env python3
"""Run service checks and single-edit KL rounds from a local JSON specification."""

import argparse
from contextlib import ExitStack, contextmanager
import errno
import json
import math
import os
from pathlib import Path
import re
import signal
from statistics import mean
import subprocess
import time
from urllib.error import URLError
from urllib.parse import urlsplit
from urllib.request import urlopen

from .weight_inventory import inventory


KL_METRIC = "pooled_forward_kl_nats_per_token"
KL_CONTEXT = ("version", "teacher", "teacher_model", "protocol", "backend", "traces_sha256",
              "teacher_cache_sha256", "top_k", "tokens", "traces", "scoring")


def write_json(path, data):
    payload = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(payload + "\n")


def number(value, label, minimum=0):
    if type(value) not in (int, float) or not math.isfinite(value) or value < minimum:
        raise ValueError(f"{label} must be a finite number >= {minimum}")
    return value


def command(spec, expected=None):
    argv = spec["argv"]
    if not isinstance(argv, list) or not argv or any(not isinstance(arg, str) for arg in argv):
        raise ValueError("Command argv must be a nonempty list of strings")
    if expected is not None and not any(arg == expected or arg.partition("=")[2] == expected for arg in argv):
        raise ValueError(f"Command argv must name {expected!r}")
    return argv, spec.get("cwd"), number(spec.get("timeout_seconds", 3600), "timeout_seconds", 1)


def stop(process):
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait()


def run(spec, log):
    argv, cwd, timeout = command(spec)
    with log.open("xb") as stdout, log.with_suffix(".stderr.log").open("xb") as stderr:
        process = subprocess.Popen(argv, cwd=cwd, stdout=stdout, stderr=stderr, start_new_session=True)
        try:
            code = process.wait(timeout=timeout)
        except BaseException:
            stop(process)
            raise
    if code:
        raise ValueError(f"Command exited with code {code}. See {log} and its stderr log")


def service_config(spec):
    engine = spec["engine"]
    if engine not in ("vllm", "sglang"):
        raise ValueError("Use engine vllm or sglang")
    endpoint = spec["endpoint"].rstrip("/")
    url = urlsplit(endpoint)
    if url.scheme not in ("http", "https") or not url.hostname or url.path or url.query or url.fragment:
        raise ValueError("Use an HTTP(S) service base URL without an API path")
    if not isinstance(spec["served_model"], str) or not spec["served_model"].strip():
        raise ValueError("Set the exact served model identity")
    tp = spec["tp"]
    if type(tp) is not int or tp < 1:
        raise ValueError("tp must be a positive integer")
    if "start" in spec:
        command(spec["start"])
    return endpoint


def probe(spec, endpoint, timeout):
    resource = "/v1/models" if spec["engine"] == "vllm" else "/get_model_info"
    with urlopen(endpoint + resource, timeout=timeout) as reply:
        data = json.load(reply)
    models = [row["id"] for row in data["data"]] if spec["engine"] == "vllm" else [data["model_path"]]
    if spec["served_model"] not in models:
        raise ValueError(f"Expected {spec['served_model']!r}, endpoint advertised {models!r}")
    if spec["engine"] == "vllm" and "model_path" in spec:
        model = next(row for row in data["data"] if row["id"] == spec["served_model"])
        if model.get("root") != spec["model_path"]:
            raise ValueError(f"vLLM model root does not match {spec['model_path']!r}")


def runtime_evidence(spec, log):
    tp = re.compile(r'(?:\btensor_parallel_size|\btp_size)["\']?\s*[:=]\s*(\d+)\b')
    kernel = re.compile(spec["kernel_pattern"]) if "kernel_pattern" in spec else None
    seen_tp = set()
    kernel_line = None
    with log.open(encoding="utf-8", errors="replace") as stream:
        for line in stream:
            seen_tp.update(int(value) for value in tp.findall(line))
            if kernel and kernel.search(line):
                kernel_line = line.strip()
    if seen_tp != {spec["tp"]}:
        raise ValueError(f"Expected TP{spec['tp']}, found TP values {sorted(seen_tp)} in {log}")
    if kernel and kernel_line is None:
        raise ValueError(f"No kernel matching {kernel.pattern!r} in {log}")
    return {"log": str(log), "tp": spec["tp"], "kernel_evidence": kernel_line}


@contextmanager
def service(spec, directory):
    endpoint = service_config(spec)
    timeout = number(spec.get("startup_timeout_seconds", 600), "startup_timeout_seconds", 1)
    process = None
    try:
        try:
            probe(spec, endpoint, 5)
        except URLError as error:
            if getattr(error.reason, "errno", None) != errno.ECONNREFUSED or "start" not in spec:
                raise
            argv, cwd, _ = command(spec["start"])
            log = directory / "server.log"
            with log.open("xb") as stream:
                process = subprocess.Popen(argv, cwd=cwd, stdout=stream, stderr=subprocess.STDOUT,
                                           start_new_session=True)
            deadline = time.monotonic() + timeout
            while True:
                remaining = deadline - time.monotonic()
                if process.poll() is not None or remaining <= 0:
                    raise ValueError(f"Service startup failed or timed out. See {log}")
                try:
                    probe(spec, endpoint, min(5, remaining))
                except (URLError, TimeoutError):
                    time.sleep(min(1, remaining))
                else:
                    break
        else:
            log = Path(spec["runtime_log"])
        if "warmup" in spec:
            run(spec["warmup"], directory / "warmup.log")
        probe(spec, endpoint, 5)
        info = runtime_evidence(spec, log)
        write_json(directory / "service.json", {**info, "engine": spec["engine"], "endpoint": endpoint,
                                                  "served_model": spec["served_model"], "started_here": process is not None})
        yield
    finally:
        if process is not None:
            stop(process)


def recipe_change(spec):
    incumbent, candidate = spec["incumbent"], spec["candidate"]
    original, trial = incumbent["recipe"], candidate["recipe"]
    if not isinstance(original, dict) or not isinstance(trial, dict) or original.keys() != trial.keys():
        raise ValueError("Both recipes must describe the same fields")
    edits = [key for key in original if json.dumps(original[key], sort_keys=True, allow_nan=False)
             != json.dumps(trial[key], sort_keys=True, allow_nan=False)]
    if len(edits) != 1:
        raise ValueError("Change exactly one recipe field")
    original_path, trial_path = (Path(side["artifact"]) for side in (incumbent, candidate))
    if not original_path.is_absolute() or not original_path.is_dir() or not trial_path.is_absolute():
        raise ValueError("Use absolute artifact paths and an existing incumbent directory")
    if (trial_path.exists() or trial_path.is_symlink()
            or original_path.resolve() in trial_path.resolve().parents):
        raise ValueError("Build into a fresh path outside the incumbent artifact")
    if incumbent["served_model"] == candidate["served_model"]:
        raise ValueError("Use distinct scored model identities")
    for field in ("build", "check"):
        command(spec[field], candidate["artifact"])
    services = []
    for side in (incumbent, candidate):
        command(side["score"], side["served_model"])
        if "service" in side:
            declared = side["service"]
            service_config(declared)
            if declared["served_model"] != side["served_model"]:
                raise ValueError("Score and service model identities differ")
            model_path = declared.get("model_path", declared["served_model"])
            if Path(model_path).resolve() != Path(side["artifact"]).resolve():
                raise ValueError("The service model path must point to the corresponding artifact")
            if declared["engine"] == "vllm" and "model_path" not in declared:
                raise ValueError("Set model_path to verify the vLLM model root")
            if declared["engine"] == "sglang" and model_path != declared["served_model"]:
                raise ValueError("Use the advertised model_path as SGLang served_model")
            services.append((declared["engine"], declared["tp"]))
        elif Path(side["served_model"]).resolve() != Path(side["artifact"]).resolve():
            raise ValueError("For in-process scoring use the artifact path as served_model")
    if services and (len(services) != 2 or services[0] != services[1]):
        raise ValueError("Use the same engine and TP for both services")
    field, = edits
    return {"field": field, "before": original[field], "after": trial[field]}


def score_result(log, served_model):
    records = []
    with log.open(encoding="utf-8", errors="replace") as stream:
        for line in stream:
            if not line.lstrip().startswith("{"):
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict) and row.get("metric") == KL_METRIC:
                records.append(row)
    if len(records) != 1 or records[0].get("candidate") != served_model:
        raise ValueError(f"Expected one pooled KL record for {served_model!r} in {log}")
    row = records[0]
    signature = {key: row[key] for key in KL_CONTEXT}
    for key in ("version", "top_k", "tokens", "traces"):
        if type(signature[key]) is not int or signature[key] < 1:
            raise ValueError(f"Invalid {key} in {log}")
    for key in ("teacher", "teacher_model", "protocol", "backend", "traces_sha256", "teacher_cache_sha256"):
        if not isinstance(signature[key], str) or not signature[key].strip():
            raise ValueError(f"Invalid {key} in {log}")
    if not isinstance(signature["scoring"], dict) or not signature["scoring"]:
        raise ValueError(f"Missing scoring options in {log}")
    signature["engine_options"] = row.get("engine_options")
    return number(row["mean_kl"], "mean_kl"), signature


def round_kl(spec, output):
    change = recipe_change(spec)
    repeats = spec.get("repeats", 2)
    if type(repeats) is not int or repeats < 1:
        raise ValueError("repeats must be a positive integer")
    gain = number(spec.get("min_kl_gain", 0), "min_kl_gain")
    expansion = spec.get("expansion")
    costs = {}
    if expansion is not None:
        if not isinstance(expansion, dict) or "min_kl_gain" in spec:
            raise ValueError("Use an expansion specification or min_kl_gain")
        objective = expansion["objective"]
        tolerance = number(expansion["max_kl_regression"], "max_kl_regression")
        if objective not in ("payload_bytes", "latency_ms", "throughput_tokens_s"):
            raise ValueError("Unsupported expansion objective")
        if objective != "payload_bytes":
            for side in ("incumbent", "candidate"):
                command(spec[side]["measure"], spec[side]["served_model"])
    log_path = output.resolve()
    for side in ("incumbent", "candidate"):
        artifact = Path(spec[side]["artifact"]).resolve()
        if log_path == artifact or artifact in log_path.parents:
            raise ValueError("Keep round logs separate from the model artifacts")
    output.mkdir(parents=True)
    write_json(output / "plan.json", spec)
    metrics = {}
    protocol = None
    try:
        run(spec["build"], output / "build.log")
        artifact = Path(spec["candidate"]["artifact"])
        if not artifact.is_dir() or artifact.is_symlink():
            raise ValueError("Build did not create a new checkpoint directory")
        run(spec["check"], output / "check.log")
        for side in ("incumbent", "candidate"):
            model = spec[side]
            directory = output / side
            directory.mkdir()
            with ExitStack() as stack:
                if "service" in model:
                    stack.enter_context(service(model["service"], directory))
                values = []
                for repeat in range(1, repeats + 1):
                    log = directory / f"kl-{repeat}.log"
                    run(model["score"], log)
                    value, signature = score_result(log, model["served_model"])
                    if protocol is not None and protocol != signature:
                        raise ValueError("KL repeats must share the teacher cache, traces and scoring protocol")
                    protocol = signature
                    values.append(value)
                metrics[side] = {"values": values, "mean_kl": mean(values), "min_kl": min(values), "max_kl": max(values)}
                if expansion is not None:
                    if objective == "payload_bytes":
                        costs[side] = inventory(model["artifact"])[objective]
                    else:
                        log = directory / "measure.json"
                        run(model["measure"], log)
                        measurement = json.loads(log.read_text())
                        if (measurement["served_model"] != model["served_model"]
                                or measurement["metric"] != objective
                                or not isinstance(measurement["protocol"], str)
                                or not measurement["protocol"].strip()):
                            raise ValueError(f"Invalid performance measurement for {side}")
                        if side == "incumbent":
                            performance_protocol = measurement["protocol"]
                        elif measurement["protocol"] != performance_protocol:
                            raise ValueError("Performance measurements must share a protocol")
                        costs[side] = number(measurement["value"], objective)
                        if costs[side] == 0:
                            raise ValueError("Expected positive performance measurement")
    except Exception as error:
        write_json(output / "result.json", {"status": "failed", "error": str(error), "best": spec["incumbent"]})
        raise
    advantage = metrics["incumbent"]["min_kl"] - metrics["candidate"]["max_kl"]
    winner = "candidate" if advantage > gain else "incumbent"
    decision = {}
    if expansion is not None:
        improved = (costs["candidate"] > costs["incumbent"] if objective == "throughput_tokens_s"
                    else costs["candidate"] < costs["incumbent"])
        within_tolerance = metrics["candidate"]["max_kl"] <= metrics["incumbent"]["min_kl"] + tolerance
        winner = "candidate" if within_tolerance and improved else "incumbent"
        decision = {"expansion": {**expansion, "measurements": costs, "within_kl_tolerance": within_tolerance,
                                  "objective_improved": improved}}
    write_json(output / "result.json", {"status": "complete", "change": change, "winner": winner,
                                        "observed_gap": advantage, "best": spec[winner],
                                        "metrics": metrics, "protocol": protocol, "acceptance": "kl_screening", **decision})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("service", "round", "search"))
    parser.add_argument("--spec", required=True, type=Path, help="Trusted local JSON specification")
    parser.add_argument("--out", required=True, type=Path, help="New log and result directory")
    args = parser.parse_args()
    try:
        spec = json.loads(args.spec.read_text(encoding="utf-8"))
        if args.action == "search":
            if spec.get("objective", "operator_latency") == "operator_latency":
                from .operator_loop import run_search
            else:
                from .search_quant import run_search
            run_search(spec, args.out)
        elif args.action == "round":
            round_kl(spec, args.out)
        else:
            args.out.mkdir(parents=True)
            with service(spec, args.out):
                if "run" in spec:
                    run(spec["run"], args.out / "probe.log")
    except (KeyError, TypeError, ValueError, OSError, re.error, subprocess.SubprocessError) as error:
        parser.exit(1, f"{args.action} failed: {error}\n")
    print(args.out / ("result.json" if args.action != "service" else "service.json"))


if __name__ == "__main__":
    main()
