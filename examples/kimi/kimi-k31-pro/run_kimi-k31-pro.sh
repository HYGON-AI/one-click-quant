#!/usr/bin/env bash
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
# Kimi-K3.1-Pro 1218-01: online W4A8 SSZ/RTN, expert parallelism, no QuaRot.
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: run_kimi-k31-pro.sh --model DIR --save-dir DIR [options]
  --calib-data FILE       Calibration JSONL (default: bundled 32 samples)
  --calib-model-code DIR  Compatible K3.1 modeling files (default: bundled)
  --nproc N               Local workers (default: 8)
  --max-layers N          Limit the run to the first N layers for validation
  --dry-run               Inspect the plan without quantizing
  --quant-plan-out FILE   Save the plan with --dry-run
EOF
}

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
ROOT="$(cd -- "$SCRIPT_DIR/../../.." && pwd -P)"
MODEL=""
SAVE_DIR=""
NPROC=8
RECIPE="$ROOT/preprocess/recipes/kimi_k31_pro.yaml"
CALIB_DATA="$SCRIPT_DIR/calibration/samples.jsonl"
KIMI_K31_CODE_DIR="$SCRIPT_DIR/modeling"
extra=()
dry_run=0
absolute_path() {
    if [[ "$1" == /* ]]; then
        printf '%s\n' "$1"
    else
        printf '%s/%s\n' "$PWD" "$1"
    fi
}
while (( $# )); do
    case "$1" in
        --model) MODEL="${2:?missing model path}"; shift 2 ;;
        --save-dir) SAVE_DIR="${2:?missing output path}"; shift 2 ;;
        --calib-data) CALIB_DATA="${2:?missing calibration path}"; shift 2 ;;
        --calib-model-code) KIMI_K31_CODE_DIR="${2:?missing model code path}"; shift 2 ;;
        --nproc) NPROC="${2:?missing worker count}"; shift 2 ;;
        --max-layers) extra+=("$1" "${2:?missing layer count}"); shift 2 ;;
        --quant-plan-out) extra+=("$1" "$(absolute_path "${2:?missing plan path}")"); shift 2 ;;
        --dry-run) dry_run=1; extra+=("$1"); shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown option $1" >&2; usage >&2; exit 2 ;;
    esac
done
if [[ -z "$MODEL" || -z "$SAVE_DIR" || ! "$NPROC" =~ ^[1-9][0-9]*$ ]]; then
    usage >&2
    exit 2
fi

# Resolve user paths before changing directory so another checkout cannot
# shadow this one when torchrun imports preprocess.fused_RTN.
MODEL="$(absolute_path "$MODEL")"
SAVE_DIR="$(absolute_path "$SAVE_DIR")"
CALIB_DATA="$(absolute_path "$CALIB_DATA")"
KIMI_K31_CODE_DIR="$(absolute_path "$KIMI_K31_CODE_DIR")"
cd -- "$ROOT"

# Transformers resolves relative imports inside one local module directory.
# Assemble the three files outside the checkpoint and the repository.
require_file() {
    if [[ ! -f "$1" ]]; then
        echo "Missing file $1" >&2
        exit 1
    fi
}
require_file "$MODEL/config.json"
require_file "$CALIB_DATA"
require_file "$KIMI_K31_CODE_DIR/modeling_kimi_k3.py"
require_file "$KIMI_K31_CODE_DIR/modeling_kimi_linear.py"
if [[ ! -f "$KIMI_K31_CODE_DIR/configuration_kimi_k3.py" ]]; then
    require_file "$MODEL/configuration_kimi_k3.py"
    runtime="$(mktemp -d "${TMPDIR:-/tmp}/kimi_k31_pro_XXXXXXXX")"
    trap 'rm -rf -- "$runtime"' EXIT
    cp -- "$MODEL/configuration_kimi_k3.py" "$KIMI_K31_CODE_DIR/modeling_kimi_k3.py" \
       "$KIMI_K31_CODE_DIR/modeling_kimi_linear.py" "$runtime/"
    KIMI_K31_CODE_DIR="$runtime"
fi
export KIMI_K31_CODE_DIR
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1

IGNORE="$(cat <<'EOR' | tr '\n' ',' | sed 's/,$//'
re:.*model\.embed_tokens(?:\..*)?$
re:.*\.block_sparse_moe\.gate$
re:.*\.routed_expert_norm(?:\..*)?$
re:.*\.(?:self_attention|mlp)_res_(?:proj|norm)(?:\..*)?$
re:.*\.output_attn_res_(?:proj|norm)(?:\..*)?$
re:.*\.self_attn\.o_proj$
re:.*\.self_attn\.kv_b_proj$
re:.*\.self_attn\.(?:f_a|f_b|b)_proj$
re:.*\.self_attn\.(?:q|k|v)_conv1d$
re:.*\.self_attn\.indexer\.(?:wk|weights_proj)(?:\..*)?$
re:.*\.self_attn\.(?:o_norm|q_a_layernorm|kv_a_layernorm)$
re:.*\.self_attn\.g_proj$
EOR
)"

FORCE_INT8="$(cat <<'EOR' | tr '\n' ',' | sed 's/,$//'
re:.*\.block_sparse_moe\.shared_experts\.(?:gate|up|down)_proj$
re:.*\.block_sparse_moe\.routed_expert_(?:up|down)_proj$
re:.*\.self_attn\.(?:q_proj|k_proj|v_proj)$
re:.*\.self_attn\.(?:q_a_proj|q_b_proj|kv_a_proj_with_mqa)$
re:.*\.self_attn\.indexer\.wq_b$
re:.*\.layers\.0\.mlp\.(?:gate|up|down)_proj$
EOR
)"

launch=(torchrun --standalone --nproc-per-node="$NPROC")
if (( dry_run )); then
    launch=(python3)
fi

"${launch[@]}" -m preprocess.fused_RTN \
  --model "${MODEL}" \
  --save-dir "${SAVE_DIR}" \
  --preprocess-recipe "${RECIPE}" \
  --resume \
  --no-quarot \
  --device cuda \
  --backend gloo \
  --ep-layout expert \
  --dtype bfloat16 \
  --bits 4 \
  --activation-bits 8 \
  --round-scale-bf16 \
  --pack-format slimquant \
  --ignore "${IGNORE}" \
  --force_int8 "${FORCE_INT8}" \
  --max-shard-size-mb 8192 \
  --calib-data "${CALIB_DATA}" \
  --calib-trust-remote-code \
  --calib-model-code "${KIMI_K31_CODE_DIR}" \
  --calib-max-samples 32 \
  --calib-max-length 1024 \
  --calib-max-tokens 1024 \
  --calib-max-bytes 2147483648 \
  --layer-budget-gb 80 \
  "${extra[@]}"
