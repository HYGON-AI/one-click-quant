"""CLI for ``python -m preprocess.fused_RTN``.

Fused preprocess -> RTN -> slimquant_w4a8 pack in one streaming pass:

    torchrun --nproc-per-node=8 -m preprocess.fused_RTN \\
        --model /path/to/Kimi-K3.1-Pro-for-quant \\
        --preprocess-recipe preprocess/recipes/kimi_k31_pro_online.yaml \\
        --save-dir /path/to/pack \\
        --calib-data /path/to/calibration.jsonl \\
        --calib-model-code /path/to/kimi-k31-runtime \\
        --bits 4 --activation-bits 8 \\
        --ignore "re:....,re:..." --force_int8 "re:...."
"""

from __future__ import annotations

import argparse
import logging
import sys
from typing import List

from preprocess.fused_RTN.quant_loop import run_fused


class _RuleList(argparse.Action):
    """Parse repeated, comma- or semicolon-separated rules for all CLI callers."""

    def __call__(self, parser, namespace, values, option_string=None):
        rules = list(getattr(namespace, self.dest) or [])
        for raw in values.replace(";", ",").split(","):
            item = raw.strip()
            if item and item not in rules:
                rules.append(item)
        setattr(namespace, self.dest, rules)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m preprocess.fused_RTN",
        description=(
            "Fused layer-wise preprocess (QuaRot / flex_*) + channel-wise RTN + "
            "slimquant_w4a8 packing. EP via torchrun; TP must be 1."
        ),
    )
    p.add_argument("--model", required=True, help="source checkpoint directory")
    p.add_argument("--save-dir", required=True, help="output pack directory")
    p.add_argument(
        "--preprocess-recipe",
        required=True,
        help="YAML recipe (same file the two-stage preprocess path uses)",
    )
    p.add_argument(
        "--act-stats", default=None,
        help="optional torch.save activation cache for Flex use_calib_acts recipes",
    )
    p.add_argument("--calib-data", help="explicit online calibration: local JSONL, mutually exclusive with --act-stats")
    p.add_argument("--calib-adapter", help="registered execution adapter; defaults to the preprocess adapter")
    p.add_argument("--calib-model-code", help="directory containing model-specific runtime code")
    p.add_argument("--calib-trust-remote-code", action="store_true", help="allow local tokenizer custom code")
    p.add_argument("--calib-max-samples", type=int, default=32)
    p.add_argument("--calib-max-length", type=int, default=2048)
    p.add_argument("--calib-max-tokens", type=int, default=32768,
                   help="retained input samples per observed module (0 means all retained samples)")
    p.add_argument("--calib-max-bytes", type=int, default=256 * 1024**2, help="retained sample byte budget per layer stage")
    p.add_argument("--calib-seed", type=int, default=1234)
    p.add_argument("--calib-max-nrmse", type=float, help="optional per-batch hidden-output error gate")
    p.add_argument("--dtype", default="bfloat16", help="compute/materialisation dtype")
    p.add_argument(
        "--device",
        default="auto",
        choices=("auto", "cuda", "cpu"),
        help="compute device for rotations/RTN (auto: cuda when available)",
    )
    p.add_argument("--backend", default=None, help="torch.distributed backend override")
    p.add_argument(
        "--ep-layout",
        default="auto",
        choices=("auto", "expert", "layer"),
        help=(
            "how to split work across ranks: 'expert' slices routed experts "
            "(Kimi-style per-expert keys), 'layer' splits decoder blocks "
            "(fused rank-3 experts, e.g. Qwen3.8); auto = adapter default"
        ),
    )
    p.add_argument(
        "--round-scale-bf16",
        dest="round_scale_bf16",
        action="store_true",
        default=None,
        help="round the RTN scale to bf16 (GPTQ parity). Default: adapter policy",
    )
    p.add_argument(
        "--no-round-scale-bf16",
        dest="round_scale_bf16",
        action="store_false",
        help="keep the fp32 RTN scale (reference Qwen3.8 packer)",
    )
    p.add_argument("--tp-size", type=int, default=1, help="must be 1 (EP only)")
    p.add_argument("--bits", type=int, default=4, help="default weight bits (4)")
    p.add_argument(
        "--activation-bits",
        type=int,
        default=8,
        help="slimquant_w4a8 requires 8 (dynamic per-token INT8 activations)",
    )
    p.add_argument(
        "--ignore",
        action=_RuleList,
        default=None,
        help="BF16 module rules (repeatable, comma/semicolon separated, 're:' ok)",
    )
    p.add_argument(
        "--force_int8",
        dest="force_int8",
        action=_RuleList,
        default=None,
        help="channel-wise INT8 module rules (repeatable, comma separated)",
    )
    p.add_argument(
        "--protect",
        action=_RuleList,
        default=None,
        help=(
            "hard BF16 protection rules (repeatable, comma separated); these "
            "cannot be overridden by --force_int8"
        ),
    )
    p.add_argument(
        "--weight-dtype",
        dest="weight_dtype",
        default="int8",
        choices=("int8", "fp8"),
        help=(
            "storage dtype for selected weights: int8 (default INT RTN) or "
            "fp8 (per-channel E4M3; requires --pack-format compressed-tensors)"
        ),
    )
    p.add_argument(
        "--pack-format",
        dest="pack_format",
        default="slimquant",
        choices=("slimquant", "compressed-tensors"),
        help=(
            "on-disk metadata style: slimquant (default; slimquant_w4a8/w8a8 + "
            "mixed_precision) or compressed-tensors (int-quantized W8A8, or "
            "float-quantized when --weight-dtype fp8; requires an all-8-bit plan)"
        ),
    )
    p.add_argument(
        "--no-reconcile-ignore",
        dest="reconcile_ignore",
        action="store_false",
        help="do not auto-append ignore rules for uncovered BF16 Linears",
    )
    p.add_argument(
        "--no-quarot",
        dest="no_quarot",
        action="store_true",
        help="skip QuaRot even when the recipe lists it (debug / GPTQ-free checks)",
    )
    p.add_argument(
        "--layer-budget-gb",
        type=float,
        default=24.0,
        help=(
            "max host/device bytes materialised per decoder block; larger blocks "
            "(Qwen3.8 PLE n-gram embedding = ~100 GiB in layer 1) are streamed in "
            "groups. Requires a recipe without whole-layer transforms"
        ),
    )
    p.add_argument(
        "--max-shard-size-mb",
        type=int,
        default=4096,
        help="flush a safetensors shard once it reaches this size",
    )
    output = p.add_mutually_exclusive_group()
    output.add_argument(
        "--resume",
        action="store_true",
        help="commit each rank after every layer and resume an identical interrupted run",
    )
    output.add_argument(
        "--overwrite-save-dir",
        action="store_true",
        help="clear a non-empty --save-dir before packing",
    )
    p.add_argument(
        "--no-verify",
        dest="verify",
        action="store_false",
        help="skip the post-pack verification pass",
    )
    p.add_argument(
        "--max-layers",
        type=int,
        default=0,
        help="debug: pack only the first N layers (produces a NON-loadable pack)",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="print the resolved quant plan and exit without packing",
    )
    p.add_argument("--quant-plan-out", help="write calibration QuantSpec JSON (requires --dry-run)")
    p.add_argument("--log-level", default="INFO")
    return p


def main(argv: List[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, str(args.log_level).upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        stream=sys.stdout,
        force=True,
    )
    if args.max_layers and not args.dry_run:
        logging.getLogger(__name__).warning(
            "--max-layers=%s: the resulting pack is a smoke artifact only",
            args.max_layers,
        )
    run_fused(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
