# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Explicit HCU smoke; optional real Kimi DSA weights, no full model allocation."""

import argparse
import json
from pathlib import Path

import torch

from preprocess.fused_RTN.rtn import pack_slimquant_rtn
from preprocess.fused_RTN.stores import DeviceWeightStore
from preprocess.quantization import QuantSpec
from preprocess.quality import QualityGate, compare_outputs
from preprocess.transforms.absorb import absorb_norm_linear
from preprocess.transforms.search import search_scales


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("HCU/CUDA is required for this explicit smoke")
    device = torch.device("cuda:0")
    torch.manual_seed(123)
    records = {"device": torch.cuda.get_device_name(0), "torch": torch.__version__, "quantizers": []}
    w, a = torch.randn(128, 64, device=device).bfloat16(), torch.randn(64, 64, device=device)
    for bits, dtype in ((4, "int8"), (8, "int8"), (8, "fp8")):
        spec = QuantSpec(bits, False, dtype)
        result = search_scales(a, [(w, spec)], search_step=0.5)
        scaled = (w.float() * result.scales).to(w.dtype)
        packed = pack_slimquant_rtn(scaled, bits, round_scale_bf16=False, weight_dtype=dtype)
        if bits == 4:
            u = packed["weight"].to(torch.uint8)
            q = torch.stack([u >> 4, u & 15], -1).reshape_as(w).float()
            q = torch.where(q >= 8, q - 16, q)
            reconstructed = q * packed["weight_scale"] * 16
        else:
            reconstructed = packed["weight"].float() * packed["weight_scale"]
        torch.testing.assert_close(spec.weight(scaled), reconstructed, rtol=0, atol=0)
        assert result.error <= result.baseline
        records["quantizers"].append({"bits": bits, "dtype": dtype, "baseline": result.baseline,
                                      "selected_error": result.error, "alpha": result.alpha, "beta": result.beta})
    if args.model:
        from preprocess.fused_RTN.moe_quant_path import ensure_moe_quant_on_path
        ensure_moe_quant_on_path()
        from preprocess.fused_RTN.models import load_checkpoint_config, resolve_checkpoint_adapter
        from preprocess.fused_RTN.layer_io import LayerLoader
        from preprocess.fused_RTN.source import SafetensorsSource
        raw = json.loads((Path(args.model) / "config.json").read_text())
        text = raw.get("text_config", raw)
        layer = text["dsa_config"]["dsa_layers"][0] - 1
        prefix = f"language_model.model.layers.{layer}.self_attn"
        norm, qb, index = [prefix + suffix for suffix in (".q_a_layernorm", ".q_b_proj", ".indexer.wq_b")]
        keys = [name + ".weight" for name in (norm, qb, index)]
        config = load_checkpoint_config(args.model)
        adapter = resolve_checkpoint_adapter(config, model_dir=args.model)
        adapter.prepare_config(config, 1)
        loader = LayerLoader(model_dir=args.model, weight_map=SafetensorsSource(args.model).load_index(),
                             mq_adapter=adapter, dtype=torch.bfloat16, device=device)
        tensors = loader.materialize(keys)
        if set(tensors) != set(keys):
            raise ValueError(f"missing DSA tensors: {set(keys) - set(tensors)}")
        tensors = {key: tensor.to(device) for key, tensor in tensors.items()}
        original = {key: value.clone() for key, value in tensors.items()}
        store = DeviceWeightStore(tensors, device)
        width = original[norm + ".weight"].numel()
        x = torch.randn(32, width, device=device)
        normalized = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)
        scale = torch.linspace(0.75, 1.25, width, device=device)
        absorb_norm_linear(store, norm, [qb, index], scale)
        results = {}
        for target in (qb, index):
            before = (normalized * original[norm + ".weight"].float()) @ original[target + ".weight"].float().T
            after = (normalized * store.get(norm + ".weight").float()) @ store.get(target + ".weight").float().T
            metrics = compare_outputs(before, after)
            QualityGate(0.02).check(metrics)
            results[target] = metrics
        records["real_weights"] = {"model": args.model, "layer": layer, "float_compensation": results,
                                    "activation_source": "synthetic; not task accuracy"}
        kda_layer = text["linear_attn_config"]["kda_layers"][0] - 1
        kda_prefix = f"language_model.model.layers.{kda_layer}.self_attn"
        fa, fb = kda_prefix + ".f_a_proj", kda_prefix + ".f_b_proj"
        local_keys = [fa + ".weight", fb + ".weight"]
        local = loader.materialize(local_keys)
        local = {k: v.to(device) for k, v in local.items()}
        store = DeviceWeightStore({k: v.clone() for k, v in local.items()}, device)
        from preprocess.adapters.kimi_k31_pro import KimiK31ProAdapter
        from preprocess.transforms.base import PreprocessContext
        from preprocess.transforms.quarot import QuaRotTransform
        ctx = PreprocessContext(model_dir=args.model, config={"text_config": text},
                                recipe={"quarot": {"local_only": True, "block_size": 32}},
                                device=device, adapter=KimiK31ProAdapter())
        QuaRotTransform().apply(store, ctx)
        x = torch.randn(32, local[fa + ".weight"].shape[-1], device=device)
        before = (x @ local[fa + ".weight"].float().T) @ local[fb + ".weight"].float().T
        after = (x @ store.get(fa + ".weight").float().T) @ store.get(fb + ".weight").float().T
        metrics = compare_outputs(before, after)
        QualityGate(0.02).check(metrics)
        records["real_weights"]["local_kda_rotation"] = metrics
    Path(args.output).write_text(json.dumps(records, indent=2) + "\n")
    print(json.dumps(records, indent=2))


if __name__ == "__main__":
    main()
