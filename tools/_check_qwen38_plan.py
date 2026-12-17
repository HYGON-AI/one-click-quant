"""Compare the fused_RTN Qwen3.8 plan with a reference SlimQuant W4A8 pack."""

import argparse
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from preprocess.fused_RTN import layer_io, targets
from preprocess.fused_RTN.models import get_fused_policy, load_checkpoint_config, resolve_checkpoint_adapter
from preprocess.fused_RTN.models.qwen_flash_next import _glob_matches
from preprocess.fused_RTN.source import SafetensorsSource

FORCE_INT8 = [
    r"re:.*self_attn\.(?:q_proj|k_proj|v_proj)$",
    r"re:.*mlp\.shared_expert\.(?:gate|up|down)_proj$",
    r"re:.*linear_attn\.(?:in_proj_qkv|in_proj_z)$",
    r"re:.*ngram_embedding\.shard_\d+$",
]


def check_plan(model: Path, ref: Path) -> bool:
    adapter = resolve_checkpoint_adapter(load_checkpoint_config(model), model_dir=str(model))
    policy = get_fused_policy(adapter)
    leaves = targets.QUANTIZABLE_LEAVES | set(policy.additional_quantizable_leaves)
    patterns = policy.additional_quantizable_leaf_patterns
    keys = layer_io.logical_source_keys(SafetensorsSource(model).load_index())
    refs = targets.module_refs_from_keys(keys, leaves=leaves, leaf_patterns=patterns)
    plan = targets.build_quant_plan(
        refs, mq_adapter=adapter, user_ignore=None, force_int8=FORCE_INT8,
        activation_bits=8, leaves=leaves, leaf_patterns=patterns,
    )

    ref_keys = SafetensorsSource(ref).load_index()
    ref_modules = {k.removesuffix(".weight_scale") for k in ref_keys if k.endswith(".weight_scale")}
    config = json.loads((ref / "config.json").read_text(encoding="utf-8"))["compression_config"]
    mixed = config["mixed_precision"]
    got = set(plan.bits)
    print(f"plan={len(got)} ref={len(ref_modules)}")
    print("missing_in_plan:", len(ref_modules - got), sorted(ref_modules - got)[:3])
    print("extra_in_plan:", len(got - ref_modules), sorted(got - ref_modules)[:3])

    ok = got == ref_modules and config["quant_method"] == "slimquant_w4a8"
    for bits, groups in ((4, ("experts",)), (8, ("w8a8_include", "ngram_embedding"))):
        patterns = [pattern for group in groups for pattern in mixed[group]["modules"]]
        expected = {m for m in ref_modules if any(_glob_matches(p, m) for p in patterns)}
        actual = {m for m, width in plan.bits.items() if width == bits}
        match = actual == expected and all(mixed[group]["weight_bits"] == bits for group in groups)
        print(f"int{bits} exact:", match, len(actual), len(expected))
        ok = ok and match
    print("ignore identical:", plan.ignore == config["ignore"])
    print("round_scale_bf16:", adapter.round_scale_bf16)
    return ok and plan.ignore == config["ignore"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Original Qwen3.8 checkpoint")
    parser.add_argument("--ref", type=Path, required=True, help="Reference SlimQuant W4A8 checkpoint")
    args = parser.parse_args()
    return 0 if check_plan(args.model, args.ref) else 1


if __name__ == "__main__":
    raise SystemExit(main())
