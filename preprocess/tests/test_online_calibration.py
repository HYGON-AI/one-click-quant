# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Behavioral tests of real forwards, state rewind, QDQ, routing, and commits."""

import copy
import json
import types
import weakref
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from torch import nn
from safetensors.torch import load_file, save_file

from preprocess.calib import select_activations
from preprocess.collect_acts import ActivationCollector
from preprocess.fused_RTN import quant_loop, resume, rtn
from preprocess.fused_RTN.cli import build_parser
from preprocess.fused_RTN.replay import RTNBackend
from preprocess.fused_RTN.online import OnlineWeightStore
from preprocess.fused_RTN.stores import DeviceWeightStore
from preprocess.online import LayerBatch, LayerModelAdapter, OnlineCalibration, register_model_adapter
from preprocess.online.base import bind_weights
from preprocess.quantization import QuantSpec
from preprocess.transforms.base import PreprocessContext
from preprocess.transforms.search import search_scales


class DenseBlock(nn.Module):
    def __init__(self, width=32):
        super().__init__()
        self.up_proj = nn.Linear(width, width, bias=False)
        self.down_proj = nn.Linear(width, width, bias=False)

    def forward(self, x):
        return self.down_proj(self.up_proj(x))


class DenseAdapter(LayerModelAdapter):
    name = "test_online_dense"

    def __init__(self, **kwargs):
        self.width = (kwargs.get("raw_config", {}).get("text_config") or {}).get("hidden_size", 32)
        self.embedding_key = "language_model.model.embed_tokens.weight"

    def prepare_inputs(self, samples, loader, device):
        w = loader.materialize([self.embedding_key])[self.embedding_key]
        result = [LayerBatch(nn.functional.embedding(s["input_ids"], w), s["attention_mask"],
                             state={"count": torch.zeros(())}).copy() for s in samples]
        loader.clear()
        return result

    def build_layer(self, index, weights, prefix, device):
        with torch.device("meta"):
            layer = DenseBlock(self.width).to(dtype=weights.get(prefix + ".up_proj.weight").dtype)
        bind_weights(layer, weights, prefix)
        return layer

    def forward(self, layer, batch):
        # Deliberate in-place mutation: every replay must get an independent state.
        batch.state["count"].add_(1)
        return LayerBatch(layer(batch.hidden) + batch.state["count"] * .01,
                          batch.mask, batch.positions, batch.state)


register_model_adapter(DenseAdapter.name, DenseAdapter)


def store_for(layer, prefix):
    return DeviceWeightStore({prefix + "." + k: v.detach().clone() for k, v in layer.state_dict().items()})


def context(specs):
    return PreprocessContext(model_dir="", config={}, recipe={}, device=torch.device("cpu"),
                             extras={"quant_specs": specs, "applied_transforms": [], "quality_records": []})


def test_recollects_stages_rewinds_state_and_propagates_quantized_output():
    torch.manual_seed(13)
    layer = DenseBlock()
    store = store_for(layer, "blocks.0")
    specs = {"blocks.0.up_proj": QuantSpec(4), "blocks.0.down_proj": QuantSpec(8)}
    batch = LayerBatch(torch.randn(1, 3, 32), torch.tensor([[1, 1, 0]]).bool(),
                       state={"count": torch.zeros(())})
    engine = OnlineCalibration(DenseAdapter(), RTNBackend(specs), [batch], device="cpu")
    ctx, observed = context(specs), []

    def first():
        observed.append(ctx.act_stats["blocks.0.down_proj"].clone())
        store.set("blocks.0.up_proj.weight", store.get("blocks.0.up_proj.weight") * 2)
        store.set("blocks.0.down_proj.weight", store.get("blocks.0.down_proj.weight") / 2)

    def second():
        observed.append(ctx.act_stats["blocks.0.down_proj"].clone())

    record = engine.process(0, store, "blocks.0", ctx,
                            [("flex_first", first), ("flex_second", second)])
    torch.testing.assert_close(observed[1], observed[0] * 2)
    assert len(observed[0]) == 2  # padding excluded
    assert batch.state["count"].item() == 0
    assert engine.batches[0].state["count"].item() == 1
    adapter = DenseAdapter()
    rebound = adapter.build_layer(0, store, "blocks.0", "cpu")
    with RTNBackend(specs).execution(rebound, "blocks.0"):
        expected = adapter.forward(rebound, batch.copy())
    torch.testing.assert_close(engine.batches[0].hidden, expected.hidden, rtol=0, atol=0)
    floating = adapter.forward(rebound, batch.copy())
    assert not torch.equal(floating.hidden, expected.hidden)
    second_layer = DenseBlock()
    second_store = store_for(second_layer, "blocks.1")
    second_specs = {"blocks.1.up_proj": QuantSpec(4), "blocks.1.down_proj": QuantSpec(4)}
    engine.backend = RTNBackend(second_specs)
    engine.process(1, second_store, "blocks.1", context(second_specs), [])
    assert engine.batches[0].state["count"].item() == 2
    assert record["quality"][0]["positions"] == 2


@pytest.mark.parametrize("bits,fp8,rounded", [(4, False, True), (8, False, False), (8, True, True)])
def test_qdq_uses_packed_codes_scale_and_preserves_source(bits, fp8, rounded):
    torch.manual_seed(21)
    layer = DenseBlock().bfloat16()
    original = copy.deepcopy(layer.state_dict())
    spec = QuantSpec(bits, rounded, "fp8" if fp8 else "int8")
    x = torch.randn(1, 4, 32).bfloat16()
    packed = rtn.pack_slimquant_rtn(layer.up_proj.weight, bits, round_scale_bf16=rounded,
                                   weight_dtype=spec.weight_dtype)
    if fp8:
        weight = packed["weight"].float() * packed["weight_scale"]
    elif bits == 8:
        weight = packed["weight"].float() * packed["weight_scale"]
    else:
        q = packed["weight"].to(torch.uint8)
        hi, lo = q >> 4, q & 15
        hi = torch.where(hi >= 8, hi.int() - 16, hi.int())
        lo = torch.where(lo >= 8, lo.int() - 16, lo.int())
        codes = torch.stack([hi, lo], -1).reshape(32, 32)
        weight = codes.float() * packed["weight_scale"] * 16
    expected = (spec.activation(x) @ weight.T).to(x.dtype)
    backend = RTNBackend({"b.up_proj": spec})
    with backend.execution(layer, "b"):
        actual = layer.up_proj(x)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert "forward" not in layer.up_proj.__dict__
    for key, value in layer.state_dict().items():
        torch.testing.assert_close(value, original[key], rtol=0, atol=0)


def test_qdq_quantizes_each_weight_chunk_once_for_repeated_replay():
    class CountingSpec:
        bits = 4

        def __init__(self):
            self.base = QuantSpec(4, True, weight_method="ssz", ssz_step=3)
            self.calls = 0

        def activation(self, x):
            return self.base.activation(x)

        def weight(self, x):
            self.calls += 1
            return self.base.weight(x)

    torch.manual_seed(30)
    layer = nn.Sequential(nn.Linear(8, 11, bias=True)).bfloat16()
    spec = CountingSpec()
    backend = RTNBackend({"b.0": spec}, chunk_rows=4)
    x = torch.randn(2, 8).bfloat16()
    with backend.execution(layer, "b"):
        first = layer(x)
        for _ in range(2):
            torch.testing.assert_close(layer(x), first, rtol=0, atol=0)
        assert spec.calls == 3  # ceil(11 / 4), independent of replay count
    qa = spec.base.activation(x)
    expected = torch.empty_like(first)
    for start in range(0, layer[0].out_features, 4):
        end = min(start + 4, layer[0].out_features)
        value = qa @ spec.base.weight(layer[0].weight[start:end]).T
        value += layer[0].bias[start:end].float()
        expected[:, start:end] = value.to(x.dtype)
    torch.testing.assert_close(first, expected, rtol=0, atol=0)
    assert "forward" not in layer[0].__dict__
    with torch.no_grad():
        layer[0].weight.add_(1)
    with backend.execution(layer, "b"):
        assert spec.calls == 6  # a new layer execution builds a fresh cache
        assert not torch.equal(layer(x), first)


@pytest.mark.parametrize("awq", [False, True])
def test_search_reference_cache_preserves_scale_and_score(awq):
    torch.manual_seed(31)
    act = torch.randn(17, 8)
    weights = [(torch.randn(9, 8).bfloat16(), QuantSpec(4, True, weight_method="ssz", ssz_step=3)),
               (torch.randn(7, 8).bfloat16(), QuantSpec(4, True, weight_method="ssz", ssz_step=3))]
    kwargs = dict(awq=awq, search_step=0.25, max_tokens=11)
    cached = search_scales(act, weights, **kwargs)
    with patch("preprocess.transforms.search._REFERENCE_CACHE_BYTES", 0):
        streaming = search_scales(act, weights, **kwargs)
    assert (cached.alpha, cached.beta) == (streaming.alpha, streaming.beta)
    torch.testing.assert_close(cached.scales, streaming.scales, rtol=0, atol=0)
    assert cached.error == streaming.error
    assert cached.baseline == streaming.baseline


def test_expert_coverage_and_explicit_missing_policies():
    class Routed(nn.Module):
        def __init__(self):
            super().__init__()
            self.experts = nn.ModuleList([nn.Linear(4, 4) for _ in range(3)])

        def forward(self, x, mask):
            valid = x[mask]
            for i in (0, 1):
                self.experts[i](valid[valid[:, 0] >= 0] if i == 0 else valid[valid[:, 0] < 0])

    block = Routed()
    x = torch.ones(1, 4, 4)
    x[0, 1, 0] = -1
    collector = ActivationCollector()
    collector.attach(block, prefix="b", mask_provider=lambda name, value: None)
    block(x, torch.tensor([[1, 1, 0, 0]]).bool())
    collector.close()
    coverage = collector.coverage()
    assert [coverage[f"b.experts.{i}"]["tokens"] for i in range(3)] == [1, 1, 0]
    ctx = context({})
    ctx.act_stats = collector.cache(quant_specs={})
    cfg = {"use_calib_acts": True}
    proxy = lambda: torch.ones(1, 4)
    with pytest.raises(ValueError, match="missing or insufficient"):
        select_activations(ctx, ["b.experts.2"], cfg, proxy)
    assert select_activations(ctx, ["b.experts.2"], {**cfg, "calib_missing": "skip"}, proxy)[0] is None
    assert select_activations(ctx, ["b.experts.2"], {**cfg, "calib_missing": "proxy"}, proxy)[1] == "weight_proxy_fallback"
    bounded = ActivationCollector(max_tokens=1)
    bounded.observe("busy", torch.randn(20, 4))
    ctx.act_stats = bounded.cache(quant_specs={})
    selected, _ = select_activations(ctx, ["busy"], {**cfg, "min_calib_tokens": 8}, proxy)
    assert len(selected) == 1 and ctx.extras["activation_statistic_count"] == 20


def test_fair_stage_budget_keeps_late_experts_and_functional_observations():
    collector = ActivationCollector(max_tokens=100, max_bytes=64, fair_share=True)
    collector.register("early", 4)
    collector.register("fused::expert:7", 4)
    collector.plan_budget()
    collector.observe("early", torch.randn(100, 4), mask=None)
    collector.observe("fused::expert:7", torch.randn(100, 4), mask=None)
    assert [len(x) for x in collector.samples.values()] == [2, 2]
    assert sum(x.numel() * x.element_size() for x in collector.samples.values()) == 64
    assert collector.coverage()["fused::expert:7"]["tokens"] == 100


def test_live_weights_share_storage_and_future_backend_can_replay_full_stream():
    from contextlib import contextmanager
    from preprocess.online import QuantizationBackend

    class InspectBackend(QuantizationBackend):
        def prepare(self, layer, replay):
            self.seen = sum(b.hidden.shape[1] for b in replay.run())

        @contextmanager
        def execution(self, layer, prefix):
            yield

    class TrackedAdapter(DenseAdapter):
        def build_layer(self, *args):
            module = super().build_layer(*args)
            module.cycle = types.MethodType(lambda owner: owner, module)
            self.last = weakref.ref(module)
            return module

    layer = DenseBlock()
    store = OnlineWeightStore({"b." + k: v.clone() for k, v in layer.state_dict().items()})
    adapter = TrackedAdapter()
    live = adapter.build_layer(0, store, "b", "cpu")
    pointer = live.up_proj.weight.data_ptr()
    store.set("b.up_proj.weight", store.get("b.up_proj.weight") * 2)
    assert pointer == store.get("b.up_proj.weight").data_ptr() == live.up_proj.weight.data_ptr()
    backend = InspectBackend()
    batches = [LayerBatch(torch.randn(1, 5, 32), state={"count": torch.zeros(())}) for _ in range(3)]
    engine = OnlineCalibration(adapter, backend, batches, device="cpu", max_tokens=1)
    engine.process(0, store, "b", context({}), [])
    assert backend.seen == 15  # not limited by the reservoir's max_tokens=1
    assert adapter.last() is None  # instance-bound method cycles cannot retain a previous layer


def read_pack(path):
    index = json.loads((path / "model.safetensors.index.json").read_text())["weight_map"]
    return {key: tensor for shard in set(index.values()) for key, tensor in load_file(path / shard).items()}


def test_invalid_input_and_disabled_quality_gate_cannot_be_silently_ignored(tmp_path):
    from preprocess.fused_RTN.online import configure
    from preprocess.online.data import load_samples
    args = build_parser().parse_args(["--model", str(tmp_path), "--save-dir", str(tmp_path / "out"),
                                      "--preprocess-recipe", "unused", "--calib-max-nrmse", "0"])
    with pytest.raises(ValueError, match="require --calib-data"):
        configure(args, {})
    data = tmp_path / "bad.jsonl"
    data.write_text('{"input_ids": [1, 2.5]}\n')
    with pytest.raises(ValueError, match="integers"):
        load_samples(data, str(tmp_path), max_samples=1, max_length=8)


def _online_pack(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "config.json").write_text(json.dumps({"model_type": "kimi_k31", "text_config": {
        "num_hidden_layers": 2, "num_experts": 0, "hidden_size": 32}}))
    torch.manual_seed(91)
    weights = {"language_model.model.embed_tokens.weight": torch.randn(48, 32).bfloat16()}
    for i in range(2):
        weights.update(store_for(DenseBlock().bfloat16(), f"language_model.model.layers.{i}")._tensors)
    save_file(weights, source / "model.safetensors")
    recipe = tmp_path / "recipe.yaml"
    data = tmp_path / "data.jsonl"
    data.write_text('{"input_ids": [1, 5, 8, 13]}\n')

    def run(out, resumable=True):
        argv = [
            "--model", str(source), "--save-dir", str(out), "--device", "cpu",
            "--preprocess-recipe", str(recipe), "--calib-data", str(data),
            "--calib-adapter", DenseAdapter.name, "--bits", "8"]
        ns = build_parser().parse_args(argv + (["--resume"] if resumable else []))
        with patch.dict("os.environ", {"KIMI_K31_CODE_DIR": str(source)}), \
             patch("torch.cuda.is_available", return_value=False):
            quant_loop.run_fused(ns)

    return run, recipe, data


def test_online_requires_a_real_hit_per_stage_across_all_layers(tmp_path):
    run, recipe, _ = _online_pack(tmp_path)
    # The first layer has no AWQ target, as in Kimi's dense first block.
    recipe.write_text("""adapter: kimi_k31_pro
transforms: [flex_awq_ssz, flex_smooth_quant]
flex_awq_ssz:
  include: ['language_model.model.layers.1.up_proj']
flex_smooth_quant:
  include: ['language_model.model.layers.*.missing_proj']
""")
    out = tmp_path / "no_smooth_targets"
    with pytest.raises(ValueError, match="flex_smooth_quant.*no calibration searches"):
        run(out)
    assert not (out / "model.safetensors.index.json").exists()
    assert not json.loads((out / ".fused_rtn.json").read_text())["complete"]


def test_actual_fused_entry_online_resume_matches_clean_and_binds_data(tmp_path):
    run, recipe, data = _online_pack(tmp_path)
    # The only real hit is in the layer restored from the checkpoint.
    recipe.write_text("""adapter: kimi_k31_pro
transforms: [flex_awq_ssz]
flex_awq_ssz:
  include: ['language_model.model.layers.0.up_proj']
""")
    clean, recovered = tmp_path / "clean", tmp_path / "recovered"
    run(clean, resumable=False)
    commit = resume.RankProgress.commit
    def interrupt(progress, bucket, **kwargs):
        if bucket == 1:
            progress.writer.flush()
            raise InterruptedError("before second calibration commit")
        return commit(progress, bucket, **kwargs)
    with patch.object(resume.RankProgress, "commit", interrupt), pytest.raises(ValueError, match="second calibration commit"):
        run(recovered)
    state_file = recovered / "rank_0" / "calibration-0.pt"
    state = torch.load(state_file, weights_only=True)
    assert state["next_layer"] == 1 and state["batches"][0]["state"]["count"] == 1
    saved_state = state_file.read_bytes()
    state_file.write_bytes(saved_state[:-1] + bytes([saved_state[-1] ^ 1]))
    with pytest.raises(ValueError, match="calibration state changed"):
        run(recovered)
    state_file.write_bytes(saved_state)
    data.write_text('{"input_ids": [1, 5, 8, 14]}\n')
    with pytest.raises(ValueError, match="incompatible"):
        run(recovered)
    data.write_text('{"input_ids": [1, 5, 8, 13]}\n')
    run(recovered)
    run(recovered)  # completed resume is a no-op
    left, right = read_pack(clean), read_pack(recovered)
    assert left.keys() == right.keys()
    for key in left:
        torch.testing.assert_close(left[key], right[key], rtol=0, atol=0)
    a = json.loads((clean / "calibration_quality.json").read_text())
    b = json.loads((recovered / "calibration_quality.json").read_text())
    assert [r["quality"] for r in a["ranks"][0]] == [r["quality"] for r in b["ranks"][0]]
    assert not list(recovered.glob("rank_*/calibration-*.pt"))
