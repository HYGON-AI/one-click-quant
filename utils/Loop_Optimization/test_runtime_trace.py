"""Portable trace and probe contracts with no dependency on an inference engine."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from .expansion import _confirm, _dispatch, _probe_row
from .hotspots import rank_windows
from .runtime_trace import correlate, loader_bindings, trace_windows


def annotation(tag, start, duration):
    return dict(cat="user_annotation", name="OCQ/" + tag, tid=1, ts=start, dur=duration)


def launch(t, corr):
    return dict(cat="cuda_runtime", tid=1, ts=t, args={"correlation": corr})


def kernel(corr, us):
    return dict(cat="kernel", name="compute", dur=us, args={"correlation": corr})


class TraceTests(unittest.TestCase):
    def test_loader_restored_on_error(self):
        class Model:
            def named_parameters(self):
                yield "violet.weight", self
        model = Model()
        original = model.weight_loader = lambda x: x
        with self.assertRaises(RuntimeError):
            with loader_bindings(model) as (stream, links):
                for _, tensor in stream([("a", 1), ("b", 2)]):
                    model.weight_loader(tensor)
                raise RuntimeError()
        self.assertIs(model.weight_loader, original)
        self.assertEqual(links["violet.weight"], {"a", "b"})

    def test_nested_and_multiple_kernels(self):
        events = [annotation("outer", 1, 8), annotation("inner", 2, 3),
                  launch(3, 1), launch(6, 2), launch(10, 3),
                  kernel(1, 7), kernel(2, 1), kernel(2, 2), kernel(3, 100)]
        self.assertEqual([e["us"] for e in correlate(events)], [3, 7])
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            correlate(events + [launch(7, 1)])

    def test_rank_average_and_coverage(self):
        with TemporaryDirectory() as d:
            meta = dict(keys=["violet.weight"], operator="apply", kind="gemm",
                        module="violet", shapes=[[1, 8]], strides=[[8, 1]], device="cuda:0")
            ranks = {}
            for rank in range(2):
                path = Path(d) / str(rank)
                events = [annotation("tag", 0, 2), launch(1, 3), kernel(3, 2 + 4*rank)]
                path.write_text(json.dumps(dict(traceEvents=events)))
                ranks[rank] = dict(trace=path, bindings={"tag": meta})
            workload = dict(name="decode", weight=.5, ranks=ranks)
            def windows():
                return list(trace_windows([workload], 2, {"violet.weight": {}}))
            groups = [dict(name="violet", candidates=[4, 8], protected=False, scheme="linear")]
            self.assertEqual(rank_windows(windows(), groups)["ranked"][0]["weighted_us"], 2)
            path.write_text(json.dumps(dict(traceEvents=events+[annotation("tag", 4, 2)])))
            with self.assertRaisesRegex(ValueError, "coverage"):
                windows()
            del ranks[1]
            with self.assertRaisesRegex(ValueError, "rank"):
                windows()


class ConfirmTests(unittest.TestCase):
    def setUp(self):
        item = dict(group="violet", candidates=[4, 8], scheme="linear",
                    cases=[dict(id="a", weight=.5, calls=2)])
        self.request = dict(hotspot=item, target={}, checkpoint_id="ck")
        samples = {k: dict(kernel=[k], compute_kernels=[k], samples_us=[v, v])
                   for k, v in [("original", 9), ("4", 5), ("8", 7)]}
        self.reply = dict(target={}, checkpoint_id="ck", group="violet", reference="original",
                          dispatch_ok=True, loadable=True, measurements={"a": samples})
        self.row = _probe_row(item, self.reply, {}, "ck")

    def confirm(self, task, decision):
        return _confirm(task, "probe_operator", self.request, self.row,
                        _dispatch(self.reply), decision, 3, 0.)

    def test_keep_only_consistent_bit(self):
        def task(action, req):
            trial = deepcopy(self.reply)
            if req["confirmation_round"] == 2:
                trial["measurements"]["a"]["4"]["samples_us"] = [10, 10]
            return trial
        result = self.confirm(task, {})
        self.assertEqual(result["allowed"], [8])
        self.assertEqual(result["us"], {"original": 9, "8": 7})

    def test_reject_switch_and_noisy_gain(self):
        for switch in (False, True):
            trial, decision = deepcopy(self.reply), {}
            for bit in ("4", "8"):
                trial["measurements"]["a"][bit]["samples_us"] = [9, 10]
            if switch:
                trial["measurements"]["a"]["4"].update(kernel=["other"], compute_kernels=["other"])
            self.assertIsNone(self.confirm(lambda a, r: trial, decision))
            self.assertEqual(decision["action"], "adapt_backend" if switch else "unstable_gain")
