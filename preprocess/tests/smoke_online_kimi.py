# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Explicit HCU real-data calibration. --mini uses random small model weights."""

import argparse
import json
from pathlib import Path

import torch
import yaml
from safetensors.torch import save_file

from preprocess.fused_RTN.cli import build_parser
from preprocess.fused_RTN.quant_loop import run_fused
from preprocess.online.kimi import KimiLayerAdapter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--model-code", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", required=True, help="new scratch directory")
    parser.add_argument("--mini", action="store_true")
    parser.add_argument("--local-quarot", action="store_true")
    parser.add_argument("--resume-existing", action="store_true", help="resume an interrupted real-checkpoint smoke")
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--length", type=int, default=32)
    parser.add_argument("--allocator-budget-gb", type=float, help="optional GiB allocator cap for memory validation")
    args = parser.parse_args()
    if args.allocator_budget_gb is not None:
        total = torch.cuda.get_device_properties(0).total_memory
        fraction = args.allocator_budget_gb * 1024**3 / total
        if not 0 < fraction <= 1:
            raise ValueError("allocator budget must be positive and no larger than device memory")
        torch.cuda.set_per_process_memory_fraction(fraction, 0)
    root = Path(args.output)
    if args.resume_existing and args.mini:
        raise ValueError("resume an existing mini pack with the fused_RTN CLI; do not regenerate source weights")
    root.mkdir(parents=True, exist_ok=args.resume_existing)
    model = Path(args.model)
    raw = json.loads((model / "config.json").read_text())
    if args.mini:
        raw = dict(raw)
        text = dict(raw["text_config"])
        text.update(hidden_size=128, intermediate_size=256, moe_intermediate_size=128,
                    routed_expert_hidden_size=64, num_experts=4, num_experts_per_token=2,
                    num_shared_experts=1, num_expert_group=1, topk_group=1, num_hidden_layers=args.layers,
                    num_attention_heads=4, num_key_value_heads=4, q_lora_rank=32, kv_lora_rank=16,
                    qk_nope_head_dim=32, qk_rope_head_dim=0, v_head_dim=32)
        text["linear_attn_config"] = {**text["linear_attn_config"], "num_heads": 4, "head_dim": 32,
                                     "kda_layers": [i for i in range(1, args.layers + 1) if i % 4],
                                     "full_attn_layers": [i for i in range(1, args.layers + 1) if not i % 4]}
        text["dsa_config"] = {**text["dsa_config"], "index_num_heads": 2, "index_head_dim": 16,
                             "index_topk": 8, "dsa_layers": text["linear_attn_config"]["full_attn_layers"]}
        raw["text_config"] = text
        model = root / "source"
        model.mkdir()
        (model / "config.json").write_text(json.dumps(raw))
        adapter = KimiLayerAdapter(model_dir=args.model, raw_config=raw, code_dir=args.model_code)
        torch.manual_seed(1234)
        embedding = torch.randn(text["vocab_size"], 128).bfloat16() * .02
        save_file({adapter.embedding_key: embedding}, model / "embedding.safetensors")
        for i in range(args.layers):
            with torch.device("cuda:0"):
                block = adapter.layer_class(adapter.config, i).bfloat16()
            with torch.no_grad():
                for name, parameter in block.named_parameters():
                    if "e_score_correction_bias" in name or "dt_bias" in name:
                        parameter.zero_()
            tensors = {f"language_model.model.layers.{i}.{n}": t.detach().cpu().contiguous()
                       for n, t in block.state_dict().items()}
            save_file(tensors, model / f"layer-{i}.safetensors")
            del block, tensors
        # Tokenize REAL text with the original vocabulary, not random token ids.
        from preprocess.online.data import load_samples
        samples = load_samples(args.data, args.model, max_samples=1, max_length=args.length,
                                trust_remote_code=True)
        data = root / "tokens.jsonl"
        data.write_text(json.dumps({"input_ids": samples[0]["input_ids"][0].tolist()}) + "\n")
    else:
        data = Path(args.data)
    recipe = yaml.safe_load(Path("preprocess/recipes/kimi_k31_pro.yaml").read_text())
    if args.local_quarot:
        recipe["transforms"].insert(0, "quarot")
        recipe["quarot"] = {"local_only": True, "block_size": 32, "seed": 1234}
    for name in ("flex_awq_ssz", "flex_smooth_quant"):
        recipe[name].update(use_calib_acts=True, calib_missing="skip", min_calib_tokens=1,
                             search_step=.5, max_search_tokens=32)
    recipe_path = root / "recipe.yaml"
    recipe_path.write_text(yaml.safe_dump(recipe))
    ignore = [r"re:.*\.block_sparse_moe\.gate$", r"re:.*\.mlp\.(gate|up|down)_proj$",
              r"re:.*\.(self_attention|mlp|output_attn)_res_(proj|norm)$",
              r"re:.*\.self_attn\.(o_proj|kv_b_proj|f_a_proj|f_b_proj|b_proj|g_proj|o_norm)$",
              r"re:.*\.self_attn\.indexer\..*"]
    force_int8 = (r"re:.*(?:\.shared_experts\.(?:gate|up|down)_proj|\.routed_expert_(?:up|down)_proj"
                  r"|\.self_attn\.(?:q_proj|k_proj|v_proj|q_a_proj|q_b_proj|kv_a_proj_with_mqa))$")
    ns = build_parser().parse_args([
        "--model", str(model), "--save-dir", str(root / "pack"), "--preprocess-recipe", str(recipe_path),
        "--calib-data", str(data), "--calib-trust-remote-code", "--calib-model-code", args.model_code,
        "--calib-max-samples", "1", "--calib-max-length", str(args.length),
        "--calib-max-tokens", "16", "--calib-max-bytes", str(64 * 1024**2),
        "--ignore", ",".join(ignore), "--force_int8", force_int8,
        "--max-layers", str(args.layers), "--layer-budget-gb", "80", "--max-shard-size-mb", "512",
        "--resume", "--device", "cuda", "--backend", "gloo",
    ])
    run_fused(ns)
    report = json.loads((root / "pack" / "calibration_quality.json").read_text())
    summary = {"weights": "random mini" if args.mini else "real checkpoint",
               "input": "real text tokenized with source tokenizer", "source_data": args.data,
               "layers": args.layers, "length": args.length, "torch": torch.__version__,
               "device": torch.cuda.get_device_name(0),
               "device_total_bytes": torch.cuda.get_device_properties(0).total_memory,
               "allocator_budget_gib": args.allocator_budget_gb,
               "max_allocated_bytes": max(m["peak_allocated_bytes"] for rank in report["ranks"]
                                          for layer in rank for m in layer["memory"]),
               "layer_quality": [r["quality"] for r in report["ranks"][0]]}
    (root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
