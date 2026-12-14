"""Small CPU regressions for scoring, measured allocation, certification and replay."""
import importlib.util
import itertools
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

if not all(importlib.util.find_spec(name) for name in ("torch", "numpy", "scipy")):
    raise unittest.SkipTest("Loop tests require PyTorch, NumPy and SciPy")

import torch

from utils.Loop_Optimization.gradient import calibrate_gradient, fake_quant, score_chunks
from utils.Loop_Optimization.operator_plan import fastest, time_us
from utils.Loop_Optimization.saturation import calibrate, cost_limit, damage, linear_forward
from utils.Loop_Optimization.search_quant import checkpoint_id
from utils.Loop_Optimization.solve_gemm_bits import sha
from skills.tests.test_search_quant import checkpoint, reviews


def calibration(rows, spec, work):
    torch.manual_seed(13)
    model = torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.SiLU(), torch.nn.Linear(16, 4)).eval()
    forward = linear_forward(model, [row["groups"] for row in rows], lambda m, x: m(x))
    return forward, [torch.randn(8, 8)]


def gradient_calibration(rows, spec, work):
    torch.manual_seed(17)
    model = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.ReLU(), torch.nn.Linear(8, 4)).eval()
    return model, [row["groups"] for row in rows], [torch.randn(32, 4)], lambda m, x: m(x).square().mean()


def execute(action, request, spec, work):
    # Synthetic artifact and evaluation receipts exercise the adapter boundary.
    root = Path(spec["teacher_checkpoint"]).parent
    if action == "bootstrap":
        return dict(checkpoint=str(root / "start"))
    if action == "build":
        for key, group in request["config_groups"].items():
            assert key == f"w{group['weights']['num_bits']}a8"
        candidate = work / "packed"
        checkpoint(candidate, 12)
        return {"checkpoint": str(candidate)}
    if action == "screen":
        return dict(checkpoint_id=request["candidate_id"], context=spec["context"],
                    assignment=request["assignment"], kl=0.001, dispatch_ok=True, artifact_ok=True,
                    long_generation_ok=not (spec.get("fail_long") and request["assignment"]["2"] == 4))
    if action == "validate":
        model = Path(request["checkpoint"])
        reject = False
        if model.name == "packed":
            build = json.loads((model.parent / "request.json").read_text())
            reject = build["assignment"]["2"] == 4
        if spec.get("adaptive"):
            assert request["mode"] == ("standard" if model.name == "start" else "extreme")
            reject = model.name == "packed" and set(build["assignment"].values()) == {4} and spec.get("reject_fastest")
        return dict(checkpoint_id=request["checkpoint_id"], context=spec["context"], dispatch_ok=True,
                    long_generation_ok=True, reviews=str(root / ("bad" if reject else "border" if spec.get("adaptive") and model.name=="packed" else "ok")))
    raise AssertionError(action)


class OperatorLoopTest(unittest.TestCase):
    def test_ceiling(self):
        self.assertEqual(cost_limit(0.2, 0), 0)
        self.assertEqual(cost_limit(0.2, 0.2), math.inf)
        self.assertAlmostEqual(damage(0.2, cost_limit(0.2, 0.03)), 0.03)
        for c, eps in [(0, 0), (1, -1), (math.nan, 0), (1, math.inf)]:
            with self.assertRaises(ValueError):
                cost_limit(c, eps)

    def test_gradient_matches_output_perturbation(self):
        torch.manual_seed(7)
        model = torch.nn.Sequential(torch.nn.Linear(5, 3)).eval()
        x = torch.randn(2, 5)
        rows = [dict(groups=["0"], allowed=[4, 8], us={"4": 1, "8": 2})]
        scores = calibrate_gradient(model, [["0"]], [x], lambda m, t: m(t).sum(), rows)
        for bit in (4, 8):
            out = torch.nn.functional.linear(fake_quant(x, 8), fake_quant(model[0].weight, bit), model[0].bias)
            self.assertAlmostEqual(scores["costs"][0][str(bit)], (model(x) - out).square().sum().item())
        self.assertFalse(model[0]._forward_hooks)
        self.assertEqual(fastest(rows, scores, scores["costs"][0]["8"], [])["bits"], [8])

    def test_streamed_probes_sum_and_validate_coverage(self):
        rows = [dict(groups=["0"], allowed=[4, 8]), dict(groups=["2"], allowed=[4, 8])]
        expected = calibrate_gradient(*gradient_calibration(rows, {}, None), rows)
        chunks = [([0, 1], gradient_calibration(rows, {}, None)) for _ in range(2)]
        actual = score_chunks(chunks, rows)
        for i in range(2):
            for bit in ("4", "8"):
                self.assertEqual(actual["costs"][i][bit], 2 * expected["costs"][i][bit])
        self.assertEqual(actual["observations"], [2, 2])
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            score_chunks([], rows)
        with self.assertRaisesRegex(ValueError, "mapping"):
            score_chunks([([0, 0], chunks[0][1])], rows)

    def test_gates_and_calibration(self):
        rows = [{"groups": ["0"]}, {"groups": ["2"]}]
        fn, batches = calibration(rows, {}, None)
        scores = calibrate(fn, batches, [4, 8], [[4, 8], [4, 8]])
        self.assertGreater(scores["reference_kl"], 0)
        for index, bit in enumerate(("4", "8")):
            total = sum(r[bit] for r in scores["costs"])
            self.assertAlmostEqual(damage(scores["c"], total), scores["endpoint_and_halves_kl"][index][0])
        with self.assertRaises(ValueError):
            calibrate(fn, [], [4, 8], [[4, 8], [4, 8]])

    def test_matches_exhaustive_search_and_keeps_original(self):
        rows = [{"groups": [str(i)], "allowed": [4, 8], "us": {"4": a, "8": b}}
                for i, (a, b) in enumerate([(3, 1), (1, 2), (2, 6)])]
        rows.append({"groups": ["protected"], "allowed": [], "us": {"original": 3}})
        scores = dict(method="aumann_shapley", c=1, costs=[{"4": 0.1, "8": 0.01}] * 3 + [{}])
        valid = [list(x) + ["original"] for x in itertools.product((4, 8), repeat=3)
                 if damage(1, sum(scores["costs"][i][str(bit)] for i, bit in enumerate(x))) <= 0.15]
        ordered = sorted(valid, key=lambda bits: time_us(rows, bits))
        for i, expected in enumerate(ordered):
            self.assertEqual(fastest(rows, scores, 0.15, ordered[:i])["bits"], expected)
        self.assertIsNone(fastest(rows, scores, 0.15, ordered))
        self.assertIsNone(fastest(rows, scores, 0, []))
        self.assertEqual(fastest(rows, scores, 1, [])["bits"], [8, 4, 4, "original"])

    def test_cli_retries_after_failed_acceptance(self):
        self.run_fixture("aumann_shapley", 3)

    def test_gradient_budget_returns_verified_reference(self):
        self.run_fixture("gradient", 1)

    def test_adaptive_continues_after_acceptance(self):
        self.run_fixture("gradient", 3, adaptive=True)

    def test_adaptive_keeps_winner_after_later_rejection(self):
        self.run_fixture("gradient", 2, adaptive=True, reject_fastest=True)

    def test_reference_needs_standard_gate(self):
        self.run_fixture("gradient", 2, adaptive=True, bad_start=True)

    def test_long_generation_failure_skips_evaluation_and_continues(self):
        self.run_fixture("gradient", 3, fail_long=True)

    def test_explicit_screen_limit_does_not_run_full_evaluation(self):
        self.run_fixture("gradient", 1, max_kl=0.0001)

    def test_optional_saturation_without_fixed_reference_cap(self):
        self.run_fixture("aumann_shapley", 3, automatic=True)

    def run_fixture(self, method, builds, adaptive=False, reject_fastest=False, bad_start=False,
                    max_kl=None, automatic=False, fail_long=False):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint(root / "teacher", 64)
            checkpoint(root / "start", 16)
            reviews(root / "teacher_reviews", 162)
            reviews(root / "border", 159)
            reviews(root / "ok", 160 if bad_start else 161)
            reviews(root / "bad", 158)
            target = dict(hardware="test", driver="v1", engine="cpu", workload="fixed", tp=1)
            spec = dict(context=dict(target, template="v1", teacher=checkpoint_id(root / "teacher")),
                        teacher_checkpoint=str(root / "teacher"),
                        teacher_reviews=str(root / "teacher_reviews"), method=method, epsilon=0.1, adapter=str(Path(__file__).resolve()),
                        measurements=str(root / "manifest.json"))

            def write(name, payload):
                path = root / name
                path.write_text(json.dumps(payload))
                return sha(path)

            op = dict(key="mm", calls=3, attribution_status="matched", communication=False, clipped_calls=0)
            trace = write("trace", {"time_unit": "microseconds", "ranks": {"0": {"operators": [op]}}})
            window = dict(profile="trace", sha256=trace, weight=3, rank=0)
            bundles = []
            for name, calls, t4, t8 in [("0", 2, 6, 1), ("2", 1, 1, 3)]:
                if adaptive and name == "0":
                    t4, t8 = 1, 6
                anchor = dict(calls=calls, rank=0, groups=[name], events_per_call=1,
                              anchor_key="mm", evidence="fixture", profile_sha256=trace)
                link = write(name + ".link", {name: anchor})
                measured = {bit: dict(kernel=[bit], compute_kernels=[bit], samples_us=[t, t, t * 2])
                            for bit, t in [("original", 10), ("4", t4), ("8", t8)]}
                if adaptive:
                    del measured["original"]
                shape = [[2, 8, 8]]
                bench = write(name + ".bench", dict(target=target, device="test", gemms=shape,
                                                    layout_id="row", measurements=measured))
                case = dict(window="decode", key="mm", gemms=shape, layout_id="row",
                            physical_callsite=name, mapping_log=name + ".link", mapping_sha256=link,
                            bench=name + ".bench", sha256=bench)
                bundles.append(dict(groups=[name], reference=8 if adaptive else 4, cases=[case]))
            write("manifest.json", dict(checkpoint_id=checkpoint_id(root / "start"), target=target,
                                        windows={"decode": window}, bundles=bundles))
            if method == "gradient":
                spec.pop("epsilon")
                spec.update(method=method, budget={"builds": builds})
            if adaptive:
                del spec["method"]
                spec.update(adaptive=True, reject_fastest=reject_fastest)
            if max_kl is not None:
                spec["max_kl"] = max_kl
            if automatic:
                del spec["epsilon"]
            if fail_long:
                spec["fail_long"] = True
            write("spec.json", spec)
            out = root / "out"
            cmd = [sys.executable, "-B", "-m", "utils.Loop_Optimization", "--spec",
                   str(root / "spec.json"), "--out", str(out)]
            for _ in range(2):
                proc = subprocess.run(cmd, capture_output=True, text=True)
                if bad_start:
                    self.assertNotEqual(proc.returncode, 0)
                    self.assertIn("accepted reference", proc.stderr)
                    return
                self.assertEqual(proc.returncode, 0, proc.stderr)
            result = json.loads((out / "result.json").read_text())
            if fail_long:
                state = json.loads((out / "state.json").read_text())
                self.assertEqual([i["verdict"] for i in state["history"]], ["long_generation_failed", "accepted"])
                self.assertIsNone(state["history"][0]["review"])
                self.assertEqual(result["recipe"]["bits"], [8, 8])
                return
            if max_kl is not None:
                state = json.loads((out / "state.json").read_text())
                self.assertEqual(state["history"][0]["verdict"], "kl_exceeded")
                self.assertIsNone(state["history"][0]["review"])
                self.assertEqual(result["checkpoint"], str(root / "start"))
                return
            if adaptive:
                state = json.loads((out / "state.json").read_text())
                history = state["history"]
                self.assertEqual(result["method"], "gradient")
                self.assertEqual(result["builds"], 2)
                self.assertEqual(result["review"]["passed"], 159)
                self.assertEqual(history[0]["verdict"], "accepted")
                self.assertGreater(history[0]["recipe"]["gradient_proxy"], state["reference_score"])
                self.assertEqual(history[1]["recipe"]["bits"], [4, 4])
                self.assertEqual(result["checkpoint"], history[0 if reject_fastest else 1]["checkpoint"])
                return
            if method == "gradient":
                self.assertEqual(result["builds"], 1)
                self.assertEqual(result["reason"], "build_budget_exhausted")
                self.assertEqual(result["checkpoint"], str(root / "start"))
                self.assertFalse((out / "aumann_shapley.json").exists())
                return
            self.assertEqual(result["builds"], 2)
            self.assertEqual(result["recipe"]["bits"], [8, 8])
            self.assertEqual(result["weighted_us"], 15)
            self.assertEqual(result["reference_weighted_us"], 39)
            self.assertEqual(len(list(out.glob("tasks/*/packed"))), 2)
            saved = json.loads((out / "state.json").read_text())
            self.assertEqual([i["verdict"] for i in saved["history"]], ["validation_failed", "accepted"])
            (root / "0.bench").write_text("{}")
            self.assertNotEqual(subprocess.run(cmd, capture_output=True).returncode, 0)
