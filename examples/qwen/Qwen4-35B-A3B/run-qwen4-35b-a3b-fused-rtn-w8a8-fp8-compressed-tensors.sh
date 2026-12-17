#!/usr/bin/env bash
# Fused RTN -> compressed-tensors float-quantized FP8 W8A8 for Qwen4-35B-A3B
# (one pass). No Flex / Smooth: FP8 has no matching fake-quant grid in
# flex_awq_ssz yet, so preprocess stays off for quality.
#
# Same module coverage as the INT8 slimquant / CT packs:
#   routed experts (fused 3D, incl. MTP)      -> FP8 E4M3 per-channel
#   self_attn q/k/v, shared_expert gate/up/down,
#   linear_attn in_proj_qkv/in_proj_z,
#   PLE ngram_embedding shard_*               -> FP8 E4M3 per-channel
#   everything else                           -> BF16 verbatim
#
# Pack metadata: quant_method=compressed-tensors, format=float-quantized
# (type=float). NOT slimquant_w8a8 / slimquant_fp8 / mixed_precision.
# Fused expert keys stay bare (source layout); K is not halved.
#
# Parallelism: --ep-layout layer. Stream oversized PLE via --layer-budget-gb.
#
# Example:
#   bash run-qwen4-35b-a3b-fused-rtn-w8a8-fp8-compressed-tensors.sh \
#     --model /path/to/Qwen4-35B-A3B \
#     --save-dir /path/to/Qwen4-35B-A3B-w8a8-fp8-compressed-tensors
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
export PYTHONPATH="${ROOT}:${PYTHONPATH:-}"

MODEL=""
SAVE_DIR=""
NPROC=4
RECIPE="${ROOT}/preprocess/recipes/qwen4_35b_a3b_fp8.yaml"
MAX_SHARD_MB=8192
EP_LAYOUT=layer
LAYER_BUDGET_GB=24
PACK_FORMAT=compressed-tensors
WEIGHT_DTYPE=fp8
IGNORE=""
EXTRA=()

usage() {
  cat <<EOF
Usage: $(basename "$0") --model MODEL_PATH --save-dir SAVE_DIR [options]

Required:
  --model PATH              HF checkpoint of Qwen4-35B-A3B
  --save-dir PATH           Output directory for the quantized model

Optional:
  --overwrite-save-dir      Explicitly clear an existing output directory before packing
  --nproc N                 GPUs per node (default: ${NPROC})
  --recipe PATH             Preprocess recipe (empty transforms; no Flex/Smooth)
                            (default: <repo>/preprocess/recipes/qwen4_35b_a3b_fp8.yaml)
  --ep-layout LAYOUT        Expert-parallel layout (default: ${EP_LAYOUT})
  --layer-budget-gb N       Per-layer streaming budget GiB (default: ${LAYER_BUDGET_GB})
  --max-shard-size-mb N     Max safetensors shard size MB (default: ${MAX_SHARD_MB})
  --pack-format FORMAT      Pack format (default: ${PACK_FORMAT})
  --weight-dtype DTYPE      Weight dtype (default: ${WEIGHT_DTYPE})
  --ignore RULES            Extra ignore rules (comma-separated)
  -h, --help

Multi-node (env): NNODES, NODE_RANK, MASTER_ADDR, MASTER_PORT
Device selection (env): HIP_VISIBLE_DEVICES / CUDA_VISIBLE_DEVICES

Extra args after -- are forwarded to preprocess.fused_RTN.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model) MODEL="${2:?--model requires a path}"; shift 2 ;;
    --save-dir) SAVE_DIR="${2:?--save-dir requires a path}"; shift 2 ;;
    --nproc) NPROC="${2:?}"; shift 2 ;;
    --recipe) RECIPE="${2:?}"; shift 2 ;;
    --ep-layout) EP_LAYOUT="${2:?}"; shift 2 ;;
    --layer-budget-gb) LAYER_BUDGET_GB="${2:?}"; shift 2 ;;
    --max-shard-size-mb) MAX_SHARD_MB="${2:?}"; shift 2 ;;
    --pack-format) PACK_FORMAT="${2:?}"; shift 2 ;;
    --weight-dtype) WEIGHT_DTYPE="${2:?}"; shift 2 ;;
    --ignore) IGNORE="${2:?}"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    --) shift; EXTRA+=("$@"); break ;;
    *) EXTRA+=("$1"); shift ;;
  esac
done

if [[ -z "${MODEL}" || -z "${SAVE_DIR}" ]]; then
  usage >&2
  exit 1
fi

# Same force list as W8A8 INT8 scripts (experts get FP8 via --bits 8 + --weight-dtype fp8).
# Includes Qwen4 PLE/MTP so the quantized module set matches the other fused scripts.
FORCE_INT8="$(cat <<'EOF' | tr '\n' ',' | sed 's/,$//'
re:.*self_attn\.(?:q_proj|k_proj|v_proj)$
re:.*mlp\.shared_expert\.(?:gate|up|down)_proj$
re:.*linear_attn\.(?:in_proj_qkv|in_proj_z)$
re:.*ngram_embedding\.shard_\d+$
re:.*\.ple\.(?:key_proj|value_proj)$
re:^mtp\.fc_(?:embedding|hidden)$
re:^mtp\.layers\.\d+\.self_attn\.o_proj$
EOF
)"

LAUNCH=(torchrun --nproc-per-node="${NPROC}")
if [ -n "${NNODES:-}" ]; then
  LAUNCH+=(
    --nnodes "${NNODES}"
    --node-rank "${NODE_RANK:-0}"
    --master-addr "${MASTER_ADDR:?NNODES set but MASTER_ADDR missing}"
    --master-port "${MASTER_PORT:-29500}"
  )
fi

ARGS=(
  --model "${MODEL}"
  --preprocess-recipe "${RECIPE}"
  --save-dir "${SAVE_DIR}"
  --dtype bfloat16
  --device auto
  --bits 8
  --activation-bits 8
  --weight-dtype "${WEIGHT_DTYPE}"
  --pack-format "${PACK_FORMAT}"
  --ep-layout "${EP_LAYOUT}"
  --no-round-scale-bf16
  --force_int8 "${FORCE_INT8}"
  --max-shard-size-mb "${MAX_SHARD_MB}"
  --layer-budget-gb "${LAYER_BUDGET_GB}"
)
if [ -n "${IGNORE}" ]; then
  ARGS+=(--ignore "${IGNORE}")
fi

echo "=== fused RTN+compressed-tensors FP8 W8A8 (no Flex/Smooth; Qwen4-35B-A3B) ==="
echo "model=${MODEL}"
echo "save=${SAVE_DIR} nproc=${NPROC} layout=${EP_LAYOUT} pack=${PACK_FORMAT} weight_dtype=${WEIGHT_DTYPE} budget=${LAYER_BUDGET_GB}GiB recipe=${RECIPE}"
echo "gpus=${HIP_VISIBLE_DEVICES:-${CUDA_VISIBLE_DEVICES:-all}}"

PYTHONUNBUFFERED=1 "${LAUNCH[@]}" -m preprocess.fused_RTN "${ARGS[@]}" "${EXTRA[@]}"
