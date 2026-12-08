#!/usr/bin/env bash
# Fused preprocess -> RTN -> compressed-tensors int-quantized W8A8 for
# Qwen4-35B-A3B (one pass).
#
# Same module coverage as Mixed-W4A8 / examples/qwen/qwen3_8-flash-next
# stages 1–4 combined, ALL selected weights channel-wise INT8:
#   routed experts (fused 3D, incl. MTP)      -> INT8 per-channel (no nibble)
#   self_attn q/k/v, shared_expert gate/up/down,
#   linear_attn in_proj_qkv/in_proj_z,
#   PLE ngram_embedding shard_*               -> INT8 per-channel
#   everything else                           -> BF16 verbatim
#
# Pack metadata: quant_method=compressed-tensors, format=int-quantized
# (not slimquant_w8a8). Fused expert keys stay bare (source layout).
#
# Parallelism: --ep-layout layer. Stream oversized PLE via LAYER_BUDGET_GB.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export PYTHONPATH="${ROOT}:${PYTHONPATH:-}"

MODEL="${MODEL:-/public/opendas/DL_DATA/llm-models/Qwen/Qwen4-35B-A3B}"
SAVE_DIR="${SAVE_DIR:-/parastor/share/wufan/model/Qwen4-35B-A3B-w8a8-compressed-tensors}"
NPROC="${NPROC:-4}"
RECIPE="${RECIPE:-${ROOT}/preprocess/recipes/qwen4_35b_a3b_rtn.yaml}"
LOG_DIR="${LOG_DIR:-${ROOT}/bash_scripts/logs}"
MAX_SHARD_MB="${MAX_SHARD_MB:-8192}"
EP_LAYOUT="${EP_LAYOUT:-layer}"
LAYER_BUDGET_GB="${LAYER_BUDGET_GB:-24}"
PACK_FORMAT="${PACK_FORMAT:-compressed-tensors}"

IGNORE="${IGNORE:-}"

FORCE_INT8="$(cat <<'EOF' | tr '\n' ',' | sed 's/,$//'
re:.*self_attn\.(?:q_proj|k_proj|v_proj)$
re:.*mlp\.shared_expert\.(?:gate|up|down)_proj$
re:.*linear_attn\.(?:in_proj_qkv|in_proj_z)$
re:.*ngram_embedding\.shard_\d+$
EOF
)"

mkdir -p "${LOG_DIR}"
LOG_FILE="${LOG_FILE:-${LOG_DIR}/run-qwen4-35b-a3b-fused-rtn-w8a8-compressed-tensors-$(date +%Y%m%d-%H%M%S).log}"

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
  --overwrite-save-dir
  --dtype bfloat16
  --device auto
  --bits 8
  --activation-bits 8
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

echo "=== fused preprocess+RTN+compressed-tensors W8A8 (Qwen4-35B-A3B) ===" | tee "${LOG_FILE}"
echo "model=${MODEL}" | tee -a "${LOG_FILE}"
echo "save=${SAVE_DIR} nproc=${NPROC} layout=${EP_LAYOUT} pack=${PACK_FORMAT} budget=${LAYER_BUDGET_GB}GiB recipe=${RECIPE}" | tee -a "${LOG_FILE}"
echo "gpus=${HIP_VISIBLE_DEVICES:-all} log=${LOG_FILE}" | tee -a "${LOG_FILE}"

PYTHONUNBUFFERED=1 "${LAUNCH[@]}" -m preprocess.fused_RTN "${ARGS[@]}" "${@}" 2>&1 | tee -a "${LOG_FILE}"
