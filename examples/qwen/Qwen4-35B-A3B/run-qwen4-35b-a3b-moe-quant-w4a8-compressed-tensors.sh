#!/usr/bin/env bash
# MoE-Quant GPTQ Mixed-W4A8 for Qwen4-35B-A3B → compressed-tensors pack.
#
# Coverage aligned with Qwen4-35B-A3B-w4a8-slimquant (no Flex / no preprocess):
#   routed experts (main GPTQ + MTP RTN)     -> INT4 channel pack-quantized
#   q/k/v, shared_expert, linear_attn qkv/z -> INT8 channel int-quantized
#   ngram / PLE / o_proj / router / HC / ... -> BF16
# Activation: dynamic per-token INT8 (--activation-bits 8).
#
# Requires: Python 3.12+, transformers with qwen4_moe (typically >=5.26).
#
# Example:
#   bash run-qwen4-35b-a3b-moe-quant-w4a8-compressed-tensors.sh \
#     --model /path/to/Qwen4-35B-A3B \
#     --save-dir /path/to/Qwen4-35B-A3B-w4a8-GPTQ-ct-intermediate \
#     --packed-dir /path/to/Qwen4-35B-A3B-w4a8-GPTQ-compressed-tensors
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
MQ="${ROOT}/utils/MoE-Quant"
export PYTHONPATH="${MQ}:${PYTHONPATH:-}"

MODEL=""
SAVE_MODEL_PATH=""
PACKED_MODEL_PATH=""
NPROC=4
DATASET=open-platypus
NUM_CALIBRATION_SAMPLES=512
MAX_SEQUENCE_LENGTH=4096
MASTER_PORT=29501
IGNORE=""

usage() {
  cat <<EOF
Usage: $(basename "$0") --model MODEL_PATH --save-dir INTERMEDIATE_DIR --packed-dir PACKED_DIR [options]

Required:
  --model PATH              HF checkpoint of Qwen4-35B-A3B
  --save-dir PATH           Intermediate GPTQ output directory
  --packed-dir PATH         Final compressed-tensors output directory

Optional:
  --nproc N                 GPUs per node (default: ${NPROC})
  --dataset NAME_OR_PATH    Calibration dataset (default: ${DATASET})
  --num-calibration-samples N
                            Calibration samples (default: ${NUM_CALIBRATION_SAMPLES})
  --max-sequence-length N   Max sequence length (default: ${MAX_SEQUENCE_LENGTH})
  --master-port PORT        torchrun master port (default: ${MASTER_PORT})
  --ignore RULES            Extra ignore rules (comma-separated)
  -h, --help

Device selection (env): HIP_VISIBLE_DEVICES / CUDA_VISIBLE_DEVICES
Offline datasets (env): HF_DATASETS_OFFLINE=1 when the dataset is already cached
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model) MODEL="${2:?--model requires a path}"; shift 2 ;;
    --save-dir) SAVE_MODEL_PATH="${2:?--save-dir requires a path}"; shift 2 ;;
    --packed-dir) PACKED_MODEL_PATH="${2:?--packed-dir requires a path}"; shift 2 ;;
    --nproc) NPROC="${2:?}"; shift 2 ;;
    --dataset) DATASET="${2:?}"; shift 2 ;;
    --num-calibration-samples) NUM_CALIBRATION_SAMPLES="${2:?}"; shift 2 ;;
    --max-sequence-length) MAX_SEQUENCE_LENGTH="${2:?}"; shift 2 ;;
    --master-port) MASTER_PORT="${2:?}"; shift 2 ;;
    --ignore) IGNORE="${2:?}"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 1
      ;;
  esac
done

if [[ -z "${MODEL}" || -z "${SAVE_MODEL_PATH}" || -z "${PACKED_MODEL_PATH}" ]]; then
  usage >&2
  exit 1
fi

FORCE_INT8="$(cat <<'EOF' | tr '\n' ',' | sed 's/,$//'
re:.*self_attn\.(?:q_proj|k_proj|v_proj)$
re:.*mlp\.shared_expert\.(?:gate|up|down)_proj$
re:.*linear_attn\.(?:in_proj_qkv|in_proj_z)$
EOF
)"

cd "${MQ}"
echo "=== MoE-Quant GPTQ W4A8 compressed-tensors (Qwen4-35B-A3B) ==="
echo "model=${MODEL}"
echo "intermediate=${SAVE_MODEL_PATH}"
echo "packed=${PACKED_MODEL_PATH}"
echo "nproc=${NPROC} dataset=${DATASET} samples=${NUM_CALIBRATION_SAMPLES} seq=${MAX_SEQUENCE_LENGTH}"
echo "gpus=${HIP_VISIBLE_DEVICES:-${CUDA_VISIBLE_DEVICES:-all}}"

ARGS=(
  --model_name_or_path "${MODEL}"
  --dataset_name_or_path "${DATASET}"
  --num_calibration_samples "${NUM_CALIBRATION_SAMPLES}"
  --max_sequence_length "${MAX_SEQUENCE_LENGTH}"
  --bits 4
  --sym
  --rel_damp 0.1
  --force_int8 "${FORCE_INT8}"
  --attn_implementation sdpa
  --dtype bfloat16
  --offload_activations
  --save_dir "${SAVE_MODEL_PATH}"
)
if [ -n "${IGNORE}" ]; then
  ARGS+=(--ignore "${IGNORE}")
fi

PYTHONUNBUFFERED=1 HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-0}" \
  torchrun --nnodes=1 --nproc-per-node="${NPROC}" --master_port "${MASTER_PORT}" \
  quant.py "${ARGS[@]}"

PYTHONUNBUFFERED=1 python pack_quantized_model.py \
  --model_name_or_path "${MODEL}" \
  --quantized_model_path "${SAVE_MODEL_PATH}" \
  --packed_model_path "${PACKED_MODEL_PATH}" \
  --dtype bfloat16 \
  --activation-bits 8 \
  --mtp-int4
