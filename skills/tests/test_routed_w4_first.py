import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import plan_to_scheme


class RoutedFirstRoundTest(unittest.TestCase):
    def test_first_round_has_only_channel_w4_and_token_a8(self):
        names = ["layers.0.experts.gate_up_proj", "layers.39.experts.down_proj"]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "targets.json"
            out = Path(tmp) / "groups.json"
            source.write_text(json.dumps(names))
            self.assertEqual(plan_to_scheme.main(["--routed-w4-targets", str(source),
                                                  "--out", str(out)]), 0)
            groups = json.loads(out.read_text())
        self.assertEqual(set(groups), {"w4a8"})
        group = groups["w4a8"]
        self.assertCountEqual(group["targets"], names)
        self.assertEqual(group["weights"]["num_bits"], 4)
        self.assertEqual(group["weights"]["strategy"], "channel")
        self.assertEqual(group["input_activations"]["num_bits"], 8)
        self.assertEqual(group["input_activations"]["strategy"], "token")
        self.assertTrue(group["input_activations"]["dynamic"])

    def test_bad_target_lists(self):
        for targets in ([], ["a", "a"], ["*"], ["re:.*"], [" a"], [None]):
            with self.subTest(targets=targets), self.assertRaises(ValueError):
                plan_to_scheme.fixed_routed_w4_groups(targets)
