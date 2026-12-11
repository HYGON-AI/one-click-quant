import errno
import gzip
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from urllib.error import URLError

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import profile_kernel_trace
import quant_agent
from weight_inventory import inventory
from shortlist_hotspots import shadow_prices, shortlist


class HotspotTest(unittest.TestCase):
    def test_two_rankings_share_one_budget(self):
        groups = {
            "large": {"eligible": True, "payload_bytes": 100, "saved_bytes": 40, "saved_us": 0},
            "hot": {"eligible": True, "payload_bytes": 15, "weighted_gemm_us": 80, "saved_us": 20},
            "cold": {"eligible": True, "payload_bytes": 10, "weighted_gemm_us": 5, "saved_bytes": 7},
            "protected": {"eligible": False, "payload_bytes": 150, "weighted_gemm_us": 90},
        }
        result = shortlist(groups, 1, 1, "size")
        self.assertEqual(result["size_hotspots"], ["large"])
        self.assertEqual(result["time_hotspots"], ["hot"])
        self.assertEqual(result["pending_gain_evidence"], ["hot"])
        self.assertEqual(result["selected"], ["large"])
        self.assertEqual(shortlist(groups, 1, 1, "latency")["selected"], ["hot"])
        self.assertEqual(shortlist(groups, 2, 0, "size")["selected"], [])


class ShadowPriceTest(unittest.TestCase):
    def setUp(self):
        self.groups = {
            "experts": {"eligible": True, "payload_bytes": 800, "weighted_gemm_us": 100,
                        "bits_current": 4, "proxy_scores": {"4": 10.0, "8": 2.0}},
            "lm_head": {"eligible": True, "payload_bytes": 2, "weighted_gemm_us": 3,
                        "bits_current": 8, "proxy_scores": {"4": 9.0, "8": 1.0}},
            "protected": {"eligible": False, "payload_bytes": 198},
        }

    def test_same_sensitivity_gain_ranks_by_what_the_volume_costs(self):
        rows = {row["group"]: row for row in shadow_prices(self.groups)}
        # Protected and non-GEMM rows still divide omega; tau only sums attributed time.
        self.assertAlmostEqual(rows["experts"]["omega"], 0.8)
        self.assertAlmostEqual(rows["protected"]["omega"], 0.198)
        self.assertAlmostEqual(rows["experts"]["tau"], 100 / 103)
        self.assertIsNone(rows["protected"]["tau"])
        # Equal delta sigma, 400x the volume share: upgrading the small row is the cheap buy.
        self.assertAlmostEqual(rows["lm_head"]["lambda"], 8000.0)
        self.assertAlmostEqual(rows["experts"]["lambda"], 10.0)
        self.assertEqual([row["group"] for row in shadow_prices(self.groups)],
                         ["lm_head", "experts", "protected"])
        self.assertEqual(rows["protected"]["lambda_status"], "no_proxy_scores")
        self.assertEqual(rows["experts"]["payload_model"], "proportional")

    def test_measured_payload_overrides_the_proportional_shortcut(self):
        self.groups["experts"].update(payload_bytes_current=800, payload_bytes_by_bits={"4": 800, "8": 1500})
        row = next(r for r in shadow_prices(self.groups) if r["group"] == "experts")
        self.assertEqual(row["payload_model"], "measured")
        self.assertAlmostEqual(row["lambda"], 8.0 / (0.8 * 0.875))

    def test_a_slower_w8_is_vetoed_however_cheap_its_sensitivity(self):
        self.groups["lm_head"]["rho"] = {"4": 1.0, "8": 1.4}
        rows = {row["group"]: row for row in shadow_prices(self.groups)}
        self.assertTrue(rows["lm_head"]["veto_upgrade"])
        self.assertNotIn("veto_upgrade", rows["experts"])

    def test_unusable_sensitivity_evidence_is_refused(self):
        for mutation in ({"proxy_scores": {"4": 10.0}},
                         {"proxy_scores": {"4": 10.0, "8": float("nan")}},
                         {"bits_current": 0},
                         {"payload_bytes_by_bits": {"4": 800, "8": 400}, "payload_bytes_current": 800}):
            with self.subTest(mutation=sorted(mutation)):
                groups = json.loads(json.dumps(self.groups))
                groups["experts"].update(mutation)
                with self.assertRaises(ValueError):
                    shadow_prices(groups)

    def test_shortlist_carries_the_table(self):
        self.assertEqual([row["group"] for row in shortlist(self.groups, 1, 1, "size")["shadow_prices"]],
                         ["lm_head", "experts", "protected"])


class RoundTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        incumbent = self.root / "baseline"
        incumbent.mkdir()
        candidate = self.root / "candidate"
        self.spec = {
            "incumbent": self.model(incumbent, 0.038, []),
            "candidate": self.model(candidate, 0.029, [39]),
            "build": {"argv": [sys.executable, "-c", "from pathlib import Path; import sys; "
                               "p = Path(sys.argv[1]); p.mkdir(); (p / 'config.json').write_text('{}')", str(candidate)]},
            "check": {"argv": [sys.executable, "-c", "from pathlib import Path; import sys; "
                               "assert (Path(sys.argv[1]) / 'config.json').is_file()", str(candidate)]},
        }

    def model(self, artifact, kl, layers, protocol="matched"):
        row = {"metric": quant_agent.KL_METRIC, "candidate": str(artifact), "mean_kl": kl, "version": 1,
               "teacher": "bf16-revision", "teacher_model": "/bf16", "protocol": protocol, "backend": "vllm",
               "traces_sha256": "traces", "teacher_cache_sha256": "cache", "top_k": 128, "tokens": 64,
               "traces": 4, "scoring": {"block_size": 16}, "engine_options": {"tensor_parallel_size": 4}}
        code = "import sys; print('engine startup log'); print(sys.argv[1])"
        return {"artifact": str(artifact), "served_model": str(artifact), "recipe": {"bf16_layers": layers, "alg": "RTN"},
                "score": {"argv": [sys.executable, "-c", code, json.dumps(row), str(artifact)]}}

    def test_select_and_keep_receipts(self):
        output = self.root / "round"
        quant_agent.round_kl(self.spec, output)
        result = json.loads((output / "result.json").read_text())
        self.assertEqual(result["winner"], "candidate")
        self.assertEqual(result["change"]["after"], [39])
        self.assertEqual(result["metrics"]["incumbent"]["values"], [0.038, 0.038])
        self.assertEqual(result["acceptance"], "kl_screening")
        self.assertTrue((output / "candidate/kl-2.log").is_file())
        self.assertTrue(Path(self.spec["incumbent"]["artifact"]).is_dir())

    def test_keeps_incumbent_without_minimum_gain(self):
        output = self.root / "round"
        self.spec["min_kl_gain"] = 0.01
        quant_agent.round_kl(self.spec, output)
        self.assertEqual(json.loads((output / "result.json").read_text())["winner"], "incumbent")

    def test_expansion_measures_payload_and_allows_bounded_regression(self):
        # The incumbent and candidate contain a packed weight and its scale.
        def checkpoint(size):
            header = json.dumps({
                "mlp.weight_packed": {"dtype": "U8", "shape": [size], "data_offsets": [0, size]},
                "mlp.weight_scale": {"dtype": "BF16", "shape": [1], "data_offsets": [size, size + 2]},
            }).encode()
            header += b" " * (-len(header) % 8)
            return len(header).to_bytes(8, "little") + header + bytes(size + 2)

        incumbent = Path(self.spec["incumbent"]["artifact"])
        candidate = Path(self.spec["candidate"]["artifact"])
        self.spec["candidate"] = self.model(candidate, 0.039, [39])
        (incumbent / "model.safetensors").write_bytes(checkpoint(32))
        self.spec["build"]["argv"][2] += "; (p / 'model.safetensors').write_bytes(%r)" % checkpoint(16)
        self.spec["expansion"] = {"objective": "payload_bytes", "max_kl_regression": 0.001}
        output = self.root / "round"
        quant_agent.round_kl(self.spec, output)
        result = json.loads((output / "result.json").read_text())
        self.assertEqual(result["winner"], "candidate")
        self.assertEqual(result["expansion"]["measurements"], {"incumbent": 34, "candidate": 18})
        (incumbent / "model.safetensors.index.json").write_text(json.dumps({
            "weight_map": {"missing": "model.safetensors"}
        }))
        with self.assertRaises(ValueError):
            inventory(incumbent)

    def test_expansion_requires_speed_gain_and_matching_protocol(self):
        self.spec["expansion"] = {"objective": "throughput_tokens_s", "max_kl_regression": 0.001}
        for side in ("candidate", "incumbent"):
            model = self.spec[side]
            row = {"metric": "throughput_tokens_s", "served_model": model["served_model"],
                   "protocol": "workload-A", "value": 100}
            model["measure"] = {"argv": [sys.executable, "-c", "import sys; print(sys.argv[1])",
                                        json.dumps(row), model["served_model"]]}
        output = self.root / "round"
        quant_agent.round_kl(self.spec, output)
        self.assertEqual(json.loads((output / "result.json").read_text())["winner"], "incumbent")
        # Second round builds a fresh artifact under the same test specification.
        old = self.spec["candidate"]["artifact"]
        new = str(self.root / "next")
        spec = json.loads(json.dumps(self.spec).replace(old, new))
        measure = spec["candidate"]["measure"]["argv"]
        measure[3] = measure[3].replace("workload-A", "workload-B")
        with self.assertRaisesRegex(ValueError, "share a protocol"):
            quant_agent.round_kl(spec, self.root / "mismatch")

    def test_rejects_incomparable_scores(self):
        candidate = Path(self.spec["candidate"]["artifact"])
        self.spec["candidate"] = self.model(candidate, 0.001, [39], "changed-tp")
        output = self.root / "round"
        with self.assertRaisesRegex(ValueError, "share the teacher cache"):
            quant_agent.round_kl(self.spec, output)
        result = json.loads((output / "result.json").read_text())
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["best"], self.spec["incumbent"])

    def test_rejects_multiple_edits_before_build(self):
        self.spec["candidate"]["recipe"]["alg"] = "GPTQ"
        with self.assertRaisesRegex(ValueError, "exactly one"):
            quant_agent.round_kl(self.spec, self.root / "round")
        self.assertFalse(Path(self.spec["candidate"]["artifact"]).exists())


class ServiceTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.spec = {"engine": "vllm", "endpoint": "http://127.0.0.1:9000", "served_model": "candidate",
                     "model_path": "/candidate", "tp": 4, "runtime_log": str(self.root / "runtime.log"),
                     "kernel_pattern": "dispatch.*W4A8"}
        Path(self.spec["runtime_log"]).write_text("tensor_parallel_size=4\ndispatch kernel W4A8\n")

    def response(self, root="/candidate"):
        return io.BytesIO(json.dumps({"data": [{"id": "candidate", "root": root}]}).encode())

    def test_reuse_verifies_root_tp_and_kernel(self):
        with patch.object(quant_agent, "urlopen", side_effect=lambda *a, **k: self.response()):
            with quant_agent.service(self.spec, self.root):
                report = json.loads((self.root / "service.json").read_text())
                self.assertFalse(report["started_here"])
                self.assertEqual(report["tp"], 4)
                self.assertEqual(report["kernel_evidence"], "dispatch kernel W4A8")

    def test_does_not_start_over_wrong_model(self):
        self.spec["start"] = {"argv": ["vllm", "serve", "/candidate"]}
        with patch.object(quant_agent, "urlopen", return_value=self.response("/other")), \
                patch.object(quant_agent.subprocess, "Popen") as launch:
            with self.assertRaisesRegex(ValueError, "model root"):
                with quant_agent.service(self.spec, self.root):
                    self.fail("Service must not be reused")
            launch.assert_not_called()

    def test_started_service_is_stopped_after_use(self):
        self.spec["start"] = {"argv": [sys.executable, "-u", "-c", "import time; "
                                       "print('tensor_parallel_size=4'); print('dispatch W4A8'); time.sleep(30)"]}

        def probe(*args, **kwargs):
            log = self.root / "server.log"
            if not log.exists() or "dispatch W4A8" not in log.read_text():
                raise URLError(ConnectionRefusedError(errno.ECONNREFUSED, "not ready"))
            return self.response()

        processes = []
        popen = quant_agent.subprocess.Popen

        def start(*args, **kwargs):
            process = popen(*args, **kwargs)
            processes.append(process)
            return process

        with patch.object(quant_agent, "urlopen", side_effect=probe), \
                patch.object(quant_agent.subprocess, "Popen", side_effect=start):
            with quant_agent.service(self.spec, self.root):
                self.assertIsNone(processes[0].poll())
            self.assertIsNotNone(processes[0].poll())


class TraceTest(unittest.TestCase):
    @staticmethod
    def event(name, timestamp, duration):
        return {"name": name, "ts": timestamp, "dur": duration, "cat": "kernel", "ph": "X", "args": {"device": 0}}

    def test_profile_can_feed_gemm_solver(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            trace = root / "trace.json.gz"
            trace.write_bytes(gzip.compress(json.dumps({"distributedInfo": {"rank": 2}, "traceEvents": [
                self.event("w4-gemm", 10, 3), self.event("w4-gemm", 14, 3),
                self.event("ncclAllReduce", 13, 4), self.event("edge", 9, 2), self.event("ignored", 17, 3),
            ]}).encode()))
            result = profile_kernel_trace.profile(trace, 2, 10, 17)
            ops = {row["name"]: row for row in result["ranks"]["2"]["operators"]}
            self.assertEqual(ops["w4-gemm"]["calls"], 2)
            self.assertEqual(ops["w4-gemm"]["device_us"], 6)
            self.assertEqual(ops["w4-gemm"]["attribution_status"], "unlinked")
            self.assertEqual(ops["edge"]["clipped_calls"], 1)
            self.assertTrue(ops["ncclAllReduce"]["communication"])
            self.assertNotIn("ignored", ops)
            with self.assertRaisesRegex(ValueError, "Trace rank"):
                profile_kernel_trace.profile(trace, 0)
            if importlib.util.find_spec("scipy") and importlib.util.find_spec("numpy"):
                from solve_gemm_bits import read_profiles, sha
                output = root / "profile.json"
                quant_agent.write_json(output, result)
                windows = {"prefill": {"profile": output.name, "sha256": sha(output), "rank": 2, "weight": 3}}
                counts, weight, _, rank = read_profiles({"windows": windows}, root)["prefill"]
                self.assertEqual(counts[ops["w4-gemm"]["key"]]["calls"], 2)
                self.assertEqual((weight, rank), (3, 2))


if __name__ == "__main__":
    unittest.main()
