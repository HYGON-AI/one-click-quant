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
