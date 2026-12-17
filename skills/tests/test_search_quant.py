"""Deterministic search-policy fixtures; the synthetic scores are not benchmark evidence."""
import json
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
from runtime_inventory import observe_forward, runtime_groups
from search_quant import candidates, checkpoint_id, paired_probe, required_screen, run_search, screen


def checkpoint(path, size):
    path.mkdir(exist_ok=True)
    name = "foreign.weight"
    header = json.dumps({name: {"dtype": "U8", "shape": [size], "data_offsets": [0, size]}}).encode()
    (path / "model.safetensors").write_bytes(struct.pack("<Q", len(header)) + header + bytes(size))


def reviews(path, count):
    with path.open("w") as stream:
        for n in range(164):
            score = {"generation_index": 0, "sample_metadata": {"task_id": f"HumanEval/{n}"},
                     "score": {"status": "success", "value": {"acc": n < count}}}
            print(json.dumps({"sample_score": score}), file=stream)


class SearchFlow(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        for name, size in (("teacher", 128), ("start", 64), ("next", 32)):
            checkpoint(self.root / name, size)
        for name, count in (("good", 156), ("limit", 153), ("bad", 152)):
            reviews(self.root / name, count)
        self.spec = dict(checkpoint=str(self.root / "start"), teacher_checkpoint=str(self.root / "teacher"),
                         teacher_reviews=str(self.root / "good"), adapter=str(Path(__file__).resolve()),
                         budget={"builds": 3, "probes": 6}, objective="size", min_gain=1,
                         context=dict(device="cpu", engine="test", tp=1, workload="fixed",
                                      template="test", teacher=checkpoint_id(self.root / "teacher")),
                         max_regression={"kl": 0.1, "acceptance": 0.01, "accepted_per_verify": 0.01,
                                         "throughput": 0.01}, test_final="limit")
        self.out = self.root / "results"

    def result(self):
        run_search(self.spec, self.out)
        return json.loads((self.out / "result.json").read_text())

    def test_promote_after_inspect_and_resume(self):
        self.assertEqual(self.result()["checkpoint"], str(self.root / "next"))
        history = json.loads((self.out / "state.json").read_text())["history"]
        self.assertEqual([r["action"] for r in history], ["inspect", "probe", "build", "accepted"])
        calls = (self.root / "calls").read_text()
        self.assertEqual(self.result()["reason"], "candidates_exhausted")
        self.assertEqual(calls, (self.root / "calls").read_text())

    def test_rollback_at_four_lost_tasks(self):
        self.spec["test_final"] = "bad"
        self.assertEqual(self.result()["checkpoint"], self.spec["checkpoint"])
        self.assertIn("rollback", (self.out / "state.json").read_text())

    def test_budget_keeps_accepted_and_lists_pending(self):
        self.spec["budget"]["probes"] = 1
        result = self.result()
        self.assertEqual(result["checkpoint"], self.spec["checkpoint"])
        self.assertEqual(result["reason"], "probe_budget_exhausted")
        self.assertEqual(result["remaining"][0]["status"], "probe")

    def test_below_threshold_skips_build(self):
        self.spec["min_gain"] = 100
        self.assertEqual(self.result()["reason"], "remaining_gain_below_threshold")
        self.assertEqual(self.result()["builds"], 0)

    def test_context_change_refuses_reuse(self):
        self.result()
        self.spec["context"]["tp"] = 2
        with self.assertRaisesRegex(ValueError, "identity changed"):
            self.result()

    def test_shared_screen(self):
        metrics = required_screen(["main", "draft"])
        base = dict(kl=0.05, acceptance=0.8, accepted_per_verify=2.0, throughput=10.0)
        result = dict(context=self.spec["context"], dispatch_ok=True, baseline=base,
                      candidate=dict(base, acceptance=0.70))
        self.assertFalse(screen(result, metrics, self.spec))
        self.assertTrue(screen(result, required_screen(["main"]), self.spec))

    def test_routed_default(self):
        groups = {"abc": dict(keys=["k"], status="observed", operation="routed_expert", impacts=["main"])}
        impls = [dict(operation="routed_expert", device="cpu", source_dtypes=["U8"], weight_bits=n, activation_bits=8,
                      id=str(n)) for n in (4, 8)]
        for bits in (4, 8):
            groups["abc"]["weight_bits"] = bits
            rows = candidates(groups, impls, {"k": {"bytes": 12, "dtype": "U8"}}, self.spec)
            self.assertEqual([r["impl"] for r in rows], ["4"])

    def test_rejected_combination_falls_back_to_intermediate(self):
        checkpoint(self.root / "last", 16)
        self.spec["test_chain"] = True
        r = self.result()
        self.assertEqual(r["builds"], 2)
        self.assertEqual(r["checkpoint"], str(self.root / "next"))
        decisions = json.loads((self.out / "state.json").read_text())["history"]
        self.assertEqual([v["action"] for v in decisions][-2:], ["rollback", "accepted"])

    def test_weighted_latency_uses_both_shapes(self):
        cases = [{"weight": 1, "shape": [1], "kernels": ["q"], "baseline": [4,5,8], "candidate": [3]},
                 {"weight": 3, "shape": [16], "kernels": ["q"], "baseline": [10], "candidate": [12]}]
        self.assertEqual(paired_probe(dict(objective="latency", cases=cases), "latency"), [35,39])

    def test_automatic_observation_schedules_the_first_candidate(self):
        try:
            import torch
        except ImportError:
            self.skipTest("requires PyTorch")
        adapter = self.root / "observed.py"
        adapter.write_text("import sys\nsys.path.insert(0, " + repr(str(Path(__file__).parent)) + ")\n"
                           "from test_search_quant import execute\n"
                           "from torch import nn, ones\n"
                           "def load_workload(checkpoint, spec, work):\n"
                           "    m = nn.Linear(8, 8, bias=False)\n"
                           "    yield m, lambda: m(ones(2,8)), 'main', {'weight':['foreign.weight']}\n")
        self.spec.update(adapter=str(adapter), implementations=[
            dict(id="small", device="cpu", operation="linear", source_dtypes=["U8"], weight_bits=4)])
        self.spec["budget"]["builds"] = 1
        r = self.result()
        self.assertEqual(r["checkpoint"], str(self.root / "next"))
        history = json.loads((self.out / "state.json").read_text())["history"]
        self.assertEqual([v["action"] for v in history], ["probe", "build", "accepted"])
        self.assertEqual(history[0]["keys"], ["foreign.weight"])

    def test_cli(self):
        spec = self.root / "spec.json"
        spec.write_text(json.dumps(self.spec))
        p = subprocess.run([sys.executable, str(SCRIPTS / "quant_agent.py"), "search", "--spec",
                            str(spec), "--out", str(self.out)], capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(json.loads((self.out / "result.json").read_text())["builds"], 1)


def execute(action, request, spec, work):
    root = Path(spec["checkpoint"]).parent
    model = Path(request["checkpoint"])
    with (root / "calls").open("a") as f:
        print(action, model.name, file=f)
    if action == "validate":
        return dict(checkpoint_id=checkpoint_id(model), context=spec["context"], dispatch_ok=True,
                    long_generation_ok=True, reviews=str(root / ("bad" if model.name=="last" else "good" if model.name=="start" else spec["test_final"])))
    if action in ("discover", "inspect"):
        status = "protected" if model.name=="next" else "observed" if action=="inspect" else "unmapped"
        if spec.get("test_chain") and model.name != "start":
            status = "observed" if model.name == "next" else "protected"
        group = dict(keys=["foreign.weight"], operation="linear", impacts=["main"], status=status)
        impl = dict(id="small", device="cpu", operation="linear", weight_bits=4, source_dtypes=["U8"])
        return dict(groups={"x": group}, implementations=[impl])
    if action == "probe":
        return dict(supported=True, baseline=64, candidate=32, objective="size", kernels=["fixture"],
                    shapes=[[32]])
    if action == "build":
        assert request["keys"] == ["foreign.weight"]
        return dict(checkpoint=str(root / ("next" if model.name=="start" else "last")))
    if action == "screen":
        return dict(context=spec["context"], baseline_id=request["baseline_id"],
                    candidate_id=request["candidate_id"], dispatch_ok=True,
                    baseline={"kl": 0.05}, candidate={"kl": 0.06})
    raise ValueError(action)


class Operations(unittest.TestCase):
    def test_dense_experts_draft_and_tied_weights(self):
        try:
            import torch
        except ImportError:
            self.skipTest("requires PyTorch")
        nn = torch.nn
        main = nn.Module()
        main.a1 = nn.Linear(4, 4, bias=False)
        main.a2 = nn.ModuleList([nn.Linear(4, 4, bias=False) for _ in range(2)])
        main.a3 = nn.Embedding(4, 4)
        draft = nn.Module()
        draft.r9 = main.a1
        keys = {k: {"bytes": 64} for k, _ in main.named_parameters()}
        keys["z99.packed"] = {"bytes": 16}
        x = torch.ones(1, 4)
        observations = [
            observe_forward(main, lambda: main.a2[0](main.a1(main.a3(torch.tensor([2])))), keys),
            observe_forward(draft, lambda: draft.r9(x), keys, impact="draft",
                            bindings={"r9.weight": ["a1.weight"]})]
        rows = {r["keys"][0]: r for r in runtime_groups(keys, observations).values()}
        self.assertEqual(rows["a1.weight"]["impacts"], ["draft", "main"])
        self.assertEqual(rows["a2.0.weight"]["operation"], "linear")
        self.assertEqual(rows["a2.1.weight"]["status"], "untriggered")
        self.assertEqual(rows["a3.weight"]["operation"], "lookup")
        self.assertEqual(rows["z99.packed"]["status"], "unmapped")
