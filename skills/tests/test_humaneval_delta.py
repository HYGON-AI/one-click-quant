import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/report_humaneval_delta.py"


def write_reviews(path, passed):
    with path.open("w") as output:
        for index in range(164):
            sample = {
                "generation_index": 0,
                "sample_metadata": {"task_id": f"HumanEval/{index}"},
                "score": {"status": "success", "value": {"acc": index < passed}},
            }
            print(json.dumps({"sample_score": sample}), file=output)


class HumanEvalAcceptanceTest(unittest.TestCase):
    def test_mode_boundaries(self):
        with tempfile.TemporaryDirectory() as tmp:
            baseline, quant = Path(tmp) / "baseline", Path(tmp) / "quant"
            write_reviews(baseline, 162)
            for mode, passed, limit, accepted in [
                (None, 161, 1, True), (None, 160, 1, False),
                ("extreme", 160, 2, True), ("extreme", 159, 2, True),
                ("extreme", 158, 2, False), ("extreme", 163, 2, True),
            ]:
                with self.subTest(mode=mode, passed=passed):
                    write_reviews(quant, passed)
                    cmd = [sys.executable, str(SCRIPT), "--baseline-reviews", str(baseline),
                           "--quant-reviews", str(quant)]
                    if mode:
                        cmd.extend(["--mode", mode])
                    result = subprocess.run(cmd, capture_output=True, text=True)
                    report = json.loads(result.stdout)
                    self.assertEqual(result.returncode, 0 if accepted else 1)
                    self.assertEqual(report["max_drop_percentage_points"], limit)
                    self.assertEqual(report["precision_ok"], accepted)
