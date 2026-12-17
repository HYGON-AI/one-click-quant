#!/usr/bin/env python3
"""Compare complete EvalScope HumanEval pass@1 reviews."""

import argparse
import gzip
import json
import sys


TASK_IDS = {"HumanEval/{}".format(index) for index in range(164)}
MAX_DROP_PP_BY_MODE = {"standard": 1, "extreme": 2}


def load_reviews(path):
    judgments = {}
    problems = {}
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            location = "{}:{}".format(path, line_number)
            try:
                sample = row["sample_score"]
                problem = sample["sample_metadata"]
                score = sample["score"]
                task_id = problem["task_id"]
                passed = score["value"]["acc"]
                if sample["generation_index"] != 0 or score["status"] != "success":
                    raise ValueError("{} requires one successful EvalScope review per task".format(location))
            except (KeyError, TypeError) as exc:
                raise ValueError("{} is not an EvalScope HumanEval review".format(location)) from exc
            if not isinstance(task_id, str) or task_id not in TASK_IDS or not isinstance(passed, bool):
                raise ValueError("{}:{} requires an official task_id and boolean passed".format(path, line_number))
            if task_id in judgments:
                raise ValueError("{}:{} duplicate task_id {}".format(path, line_number, task_id))
            judgments[task_id] = passed
            problems[task_id] = problem
    if len(judgments) != len(TASK_IDS):
        raise ValueError("{} contains {}/{} required tasks".format(path, len(judgments), len(TASK_IDS)))
    return judgments, problems


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-reviews", required=True, help="BF16 EvalScope HumanEval review JSONL")
    parser.add_argument("--quant-reviews", required=True, help="Quantized model EvalScope HumanEval review JSONL")
    parser.add_argument("--mode", choices=MAX_DROP_PP_BY_MODE, default="standard",
                        help="HumanEval acceptance mode: standard (1 pp) or extreme (2 pp)")
    args = parser.parse_args()
    max_drop_pp = MAX_DROP_PP_BY_MODE[args.mode]
    try:
        baseline, baseline_problems = load_reviews(args.baseline_reviews)
        quantized, quantized_problems = load_reviews(args.quant_reviews)
        if baseline_problems != quantized_problems:
            raise ValueError("EvalScope reviews must contain the same HumanEval problem metadata")
    except (OSError, ValueError, EOFError) as exc:
        print("error: {}".format(exc), file=sys.stderr)
        return 2

    total = len(TASK_IDS)
    baseline_passed = sum(baseline.values())
    quant_passed = sum(quantized.values())
    delta = quant_passed - baseline_passed
    precision_ok = -delta * 100 <= max_drop_pp * total
    print(json.dumps({
        "total": total,
        "baseline_passed": baseline_passed,
        "quant_passed": quant_passed,
        "baseline_pass_at_1": baseline_passed / total,
        "quant_pass_at_1": quant_passed / total,
        "delta_percentage_points": 100 * delta / total,
        "drop_percentage_points": 100 * max(0, -delta) / total,
        "mode": args.mode,
        "max_drop_percentage_points": max_drop_pp,
        "precision_ok": precision_ok,
    }, indent=2))
    return 0 if precision_ok else 1


if __name__ == "__main__":
    sys.exit(main())
