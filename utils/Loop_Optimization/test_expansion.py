"""Real eager traces on anonymous weights. Timings and reviews in policy fixtures are synthetic."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch
from torch import nn
from safetensors.torch import save_file

from skills.tests.test_search_quant import reviews
from utils.Loop_Optimization.discovery import discover
from utils.Loop_Optimization.hotspots import capture, rank_windows
from utils.Loop_Optimization.expansion import _probe_row
from utils.Loop_Optimization.operator_loop import run_search
from utils.Loop_Optimization.operator_probe import measure
from utils.Loop_Optimization.search_quant import checkpoint_id
from utils.Loop_Optimization.weight_inventory import inventory


class Anonymous(nn.Module):
    def __init__(self):
        super().__init__()
        self.amber = nn.Embedding(20, 8)
        self.birch = nn.Linear(8, 8)
        self.cedar = nn.Linear(8, 8)

    def forward(self, x):
        return self.cedar(self.birch(self.amber(x)))


def profile_workloads(checkpoint, spec):
    m = Anonymous().eval()
    x = torch.arange(4)
    m(x)
    yield dict(name="prefill", weight=0.25, model=m, run=lambda: m(x))
    yield dict(name="decode", weight=0.75, model=m, run=lambda: (m(x[:1]), m(x[:1])))


def gradient_calibration(rows, spec, output):
    return Anonymous().eval(), [r["groups"] for r in rows], [torch.arange(4)], lambda m, x: m(x).sum()


def execute(action, request, spec, work):
    if action == "validate":
        return dict(checkpoint_id=request["checkpoint_id"], context=spec["context"], dispatch_ok=True,
                    long_generation_ok=True, reviews=spec["teacher_reviews"])
    if action == "probe_operator":
        item = request["hotspot"]
        if spec.get("adapt") and "reason" not in request:
            return dict(checkpoint_id=request["checkpoint_id"],target=request["target"],group=item["group"],
                        status="unsupported",reason="test missing path")
        samples = {str(bit): dict(compute_kernels=[str(bit)], kernel=[str(bit)], samples_us=[t, t, t*20])
                   for bit,t in (("original",10),(8,5),(4,4)) if bit=="original" or bit in item["candidates"]}
        return dict(checkpoint_id=request["checkpoint_id"], target=request["target"], group=item["group"],
                    reference="original", measurements={c["id"]: samples for c in item["cases"]},
                    dispatch_ok=True, loadable=True)
    if action == "build":
        assert "amber" not in str(request["config_groups"])
        if request["assignment"].get("amber") == 8:
            assert request["special_schemes"]["amber"] == "row_int8"
        save_file(Anonymous().state_dict(),work/"model.safetensors")
        return dict(checkpoint=str(work))
    if action == "screen":
        return dict(context=spec["context"], checkpoint_id=request["candidate_id"], assignment=request["assignment"],
                    dispatch_ok=True, artifact_ok=True, long_generation_ok=True, kl=0.01)
    raise AssertionError(action)


def adapt_operator(request, spec, work):
    return execute("probe_operator", request, spec, work)


class Expansion(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.ck = self.root/"checkpoint"
        self.ck.mkdir()
        save_file(Anonymous().state_dict(),self.ck/"model.safetensors")
        (self.ck/"config.json").write_text("{}")
        reviews(self.root/"reviews",161)
        self.spec = dict(teacher_checkpoint=str(self.ck), checkpoint=str(self.ck),
                         teacher_reviews=str(self.root/"reviews"), adapter=str(Path(__file__).resolve()),
                         context=dict(teacher=checkpoint_id(self.ck), template="v1", hardware="cpu",
                                      engine="torch", workload="both", tp=1, driver="test"),
                         expansion=dict(batch=1), budget=dict(builds=3), max_proxy=1e9)

    def test_end_to_end_and_resume(self):
        result = run_search(self.spec, self.root/"run")
        self.assertEqual(result, run_search(self.spec, self.root/"run"))
        self.assertEqual(result["expansion"]["probes"],3)
        self.assertEqual(result["recipe"]["assignment"],dict(amber=8, birch=4, cedar=4))
        self.assertEqual(result["weighted_us"], (5+4+4)*1.75)
        self.assertEqual(result["reference_weighted_us"], 30*1.75)
        self.assertEqual({x["active"] for x in result["waves"]},{1,2,3})
        self.assertEqual(result["builds"],3)

    def test_separate_budget_and_protected(self):
        spec = dict(self.spec, protected_groups=["amber"], budget=dict(probes=1,builds=1))
        result=run_search(spec,self.root/"run")
        self.assertEqual(len(result["expansion"]["pending"]),1)
        self.assertNotIn("amber",result["recipe"]["assignment"])
        self.assertEqual(result["expansion"]["probes"],1)

    def test_real_dispatch_and_unknown_names(self):
        tensors = inventory(self.ck,details=True)["tensors"]
        m = Anonymous().eval()
        x = torch.arange(3)
        w = capture(m,lambda:m(x),tensors,name="new")
        for e in w["events"]:
            e["us"] = 2 if e["module"] == "amber" else 1
        v = dict(w,name="other",weight=3,events=w["events"]*2)
        rows = rank_windows([w,v],discover(self.ck)["groups"])["ranked"]
        self.assertEqual([r["weighted_us"] for r in rows],[14,7,7])
        self.assertEqual(rows[0]["scheme"],"row_int8")
        self.assertEqual(rows[0]["cases"][0]["keys"],["amber.weight"])
        self.assertTrue(rows[0]["cases"][0]["kernels"])
        self.assertTrue(all(not layer._forward_hooks for layer in m.modules()))
        with self.assertRaises(ValueError):
            rank_windows([w,w], discover(self.ck)["groups"])

    def test_tied_and_activation_only_operators(self):
        m = Anonymous().eval()
        m.cedar.weight = m.birch.weight
        tensors = inventory(self.ck,details=True)["tensors"]
        x = torch.rand(2,2,2)
        w = capture(m,lambda:(m(torch.arange(3)),torch.bmm(x,x)),tensors,name="tied")
        report = rank_windows([w],discover(self.ck)["groups"])
        self.assertEqual([r["group"] for r in report["ranked"]],["amber"])
        self.assertEqual({r["reason"] for r in report["unresolved"]},
                         {"resolve_shared_or_fused","unbound_or_activation_only"})

    def test_reject_partial_measurement(self):
        task = dict(group="a", cases=[{"id":"only"}])
        reply = dict(group="a",target={},checkpoint_id="abc",dispatch_ok=True,loadable=True,measurements={})
        with self.assertRaisesRegex(ValueError,"cover every"):
            _probe_row(task,reply,{},"abc")

    def test_retry_unsupported_probe(self):
        result=run_search(dict(self.spec,adapt=True), self.root/"adapt")
        self.assertTrue(all(d["adaptation_attempted"] for d in result["expansion"]["decisions"]))
        self.assertEqual(result["expansion"]["added"],3)

    def test_confirmations_use_distinct_tasks_and_resume(self):
        spec = dict(self.spec, expansion=dict(confirm_rounds=2))
        out = self.root/"confirmed"
        result = run_search(spec, out)
        self.assertEqual(result, run_search(spec, out))
        self.assertEqual(result["expansion"]["added"], 3)
        for row in result["expansion"]["decisions"]:
            self.assertEqual(len(row["replicates_us"]), 3)
        tasks = [json.loads(f.read_text()) for f in (out/"tasks").glob("*/request.json")]
        self.assertEqual(sorted(t["confirmation_round"] for t in tasks if "confirmation_round" in t),
                         [1, 1, 1, 2, 2, 2])

    def test_empty_probe_budget(self):
        result=run_search(dict(self.spec,budget={"probes":0}),self.root/"empty")
        self.assertEqual(result["builds"],0)
        self.assertEqual(result["checkpoint"],str(self.ck))
        self.assertEqual(len(result["expansion"]["pending"]),3)

    def test_kernel_probe(self):
        x=torch.randn(32,32)
        data=measure({"original":(lambda:torch.mm(x,x),lambda k:k=="aten::mm")},"cpu",4)
        self.assertEqual(len(data["original"]["samples_us"]),4)
        self.assertGreater(data["original"]["median_us"],0)

    @unittest.skipUnless(torch.cuda.is_available(),"CUDA not available")
    def test_device_kernels(self):
        # Kineto can stay CPU-only after a CPU profile in the same process.
        # Start a fresh worker and keep all device assertions in that worker.
        import subprocess
        import sys
        subprocess.run([sys.executable, "-c",
                        "from utils.Loop_Optimization.test_expansion import Expansion; "
                        "case = Expansion(); case.setUp(); "
                        "case._check_device_kernels(); case.doCleanups()"],
                       check=True)

    def _check_device_kernels(self):
        m = Anonymous().eval().cuda()
        x = torch.arange(4,device="cuda")
        m(x)
        tensors = inventory(self.ck,details=True)["tensors"]
        w = capture(m,lambda:m(x),tensors,name="gpu")
        result = rank_windows([w],discover(self.ck)["groups"])
        self.assertEqual(len(result["ranked"]),3)
        for event in w["events"]:
            self.assertTrue(event["kernels"])
            self.assertEqual(event["timing"],"device")
            self.assertGreater(event["us"],0)
