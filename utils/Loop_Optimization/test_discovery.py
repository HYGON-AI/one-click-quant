"""Header-only discovery fixtures: no accelerator or model download required."""
import json
from math import prod
from pathlib import Path
import tempfile
import unittest

from .discovery import discover


class DiscoveryTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def build(self, fields, **config):
        (self.root / "config.json").write_text(json.dumps(config))
        metadata = {}
        cursor = 0
        for name, (dtype, shape) in fields.items():
            nbytes = prod(shape) * (2 if dtype == "BF16" else 1)
            metadata[name] = dict(dtype=dtype, shape=shape, data_offsets=[cursor, cursor + nbytes])
            cursor += nbytes
        header = json.dumps(metadata).encode()
        shard = self.root / "source.safetensors"
        shard.write_bytes(len(header).to_bytes(8, "little") + header + bytes(cursor))
        index = {"weight_map": dict.fromkeys(metadata, shard.name)}
        (self.root / "model.safetensors.index.json").write_text(json.dumps(index))

    def groups(self, **kwargs):
        result = discover(self.root, **kwargs)
        self.assertEqual(sum(g["bytes"] for g in result["groups"]), result["payload_bytes"])
        self.assertEqual(sum(g["tensor_count"] for g in result["groups"]), result["tensor_count"])
        return {g["name"]: g for g in result["groups"]}

    def test_expert_groups_are_separate_and_include_scales(self):
        self.build({
            "blocks.13.ffn.experts.0.up.weight": ("I8", [2, 16]),
            "blocks.13.ffn.experts.0.up.scale": ("F8_E8M0", [2, 1]),
            "blocks.13.ffn.experts.1.up.weight": ("I8", [2, 16]),
            "blocks.13.ffn.experts.1.up.scale": ("F8_E8M0", [2, 1]),
            "blocks.13.ffn.shared_experts.up.weight": ("BF16", [2, 32]),
            "draft.4.ffn.experts.3.up.weight": ("BF16", [2, 32]),
            "blocks.13.ffn.gate.weight": ("BF16", [2, 32]),
            "blocks.13.ffn_norm.weight": ("BF16", [32]),
        }, quantization_config={"expert_dtype": "fp4"})
        groups = self.groups()
        expert = groups["blocks.13.ffn.experts"]
        self.assertEqual(expert["role"], "routed_experts")
        self.assertEqual(expert["expert_count"], 2)
        self.assertEqual(expert["encoding"], "mxfp4")
        self.assertEqual(expert["bytes"], 68)
        self.assertEqual(groups["blocks.13.ffn.shared_experts"]["role"], "shared_experts")
        self.assertEqual(groups["draft.4.ffn.experts"]["role"], "draft_experts")
        for name in ["blocks.13.ffn.gate", "blocks.13.ffn_norm"]:
            self.assertEqual(groups[name]["candidates"], ["original"])

    def test_unfamiliar_observed_lookup_and_shared_weights(self):
        self.build({"gamma.weight": ("BF16", [8, 4]), "aux.weight": ("BF16", [4, 4])})
        observations = {"gamma.weight": {"ops": {"aten.embedding.default": {}}, "impact": "draft"},
                        "aux.weight": {"ops": {}, "impact": "main"}}
        groups = self.groups(runtime=observations)
        self.assertEqual(groups["gamma"]["op"], "lookup")
        self.assertEqual(groups["gamma"]["candidates"], ["original", 8])
        self.assertIn("draft_acceptance", groups["gamma"]["tasks"])
        self.assertEqual(groups["aux"]["status"], "untriggered")
        self.assertIn("trace_main", groups["aux"]["tasks"])
        other = {"gamma.weight": {"ops": {"aten.mm.default": {}}, "impact": "main"}}
        group = self.groups(runtime=[observations, other])["gamma"]
        self.assertEqual(group["branch"], "shared")
        self.assertEqual(group["reason"], "resolve_shared_storage")
        with self.assertRaises(ValueError):
            self.groups(runtime={"wrong": {}})

    def test_draft_pair_and_explicit_protection(self):
        self.build({
            "mtp.4.markov_head.embed.weight": ("BF16", [8, 4]),
            "mtp.4.markov_head.head.weight": ("BF16", [8, 4]),
            "head.weight": ("BF16", [8, 4]),
            "blocks.7.attn.indexer.projection.weight": ("BF16", [3, 4])
        }, text_config={"dspark_block_size": 4})
        groups = self.groups()
        self.assertEqual(groups["mtp.4.markov_head"]["count"], 2)
        self.assertEqual(groups["head"]["branch"], "shared")
        self.assertIn("topk_overlap", groups["blocks.7.attn.indexer.projection"]["tasks"])
        self.assertEqual(self.groups(protected=["head"])["head"]["candidates"], ["original"])
        with self.assertRaises(ValueError):
            self.groups(protected=["unknown"])

    def test_tied_and_incomplete_groups_remain_original(self):
        self.build({
            "embed_tokens.weight": ("BF16", [8, 4]),
            "lm_head.weight": ("BF16", [8, 4]),
            "draft.3.markov_head.head.weight": ("BF16", [8, 4]),
        }, tie_word_embeddings=True)
        for item in self.groups().values():
            self.assertEqual(item["candidates"], ["original"])
            self.assertTrue(item["tasks"])
