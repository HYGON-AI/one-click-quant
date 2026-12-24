#!/usr/bin/env bash
# MoE-Quant GPTQ Mixed-W4A8 for Qwen4-35B-A3B → compressed-tensors pack.
#
# Default coverage (no Flex / no preprocess):
#   routed experts (main GPTQ + MTP RTN)     -> INT4 channel pack-quantized
#   q/k/v, shared_expert, linear_attn qkv/z -> INT8 channel int-quantized
#   ngram / PLE / o_proj / router / HC / ... -> BF16
# Activation: dynamic per-token INT8 (--activation-bits 8).
# --ple-mtp-w8a8 uses the SlimQuant plan and CPU RTN for PLE/ngram and MTP
# (including routed experts, fc_embedding, fc_hidden and attention o_proj).
#
# Calibration and legacy packing require transformers with qwen4_moe.
#
# Example:
#   bash run-qwen4-35b-a3b-moe-quant-w4a8-compressed-tensors.sh \
#     --model /path/to/Qwen4-35B-A3B \
#     --pack-only /path/to/Qwen4-35B-A3B-w4a8-GPTQ-ct-intermediate \
#     --ple-mtp-w8a8 --packed-dir /path/to/w4a8-compressed-tensors-ple-mtp
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
MQ="${ROOT}/utils/MoE-Quant"
export PYTHONPATH="$MQ:$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1

MODEL=""
SAVE_MODEL_PATH=""
PACKED_MODEL_PATH=""
NPROC=4
DATASET=open-platypus
NUM_CALIBRATION_SAMPLES=512
MAX_SEQUENCE_LENGTH=4096
MASTER_PORT=29501
IGNORE=""
PACK_ONLY=0
PLE_MTP_W8A8=0
CHECK_ARGS=()
MAX_SHARD_MB=""

usage() {
  cat <<EOF
Usage: $(basename "$0") --model MODEL_PATH --save-dir INTERMEDIATE_DIR --packed-dir PACKED_DIR [options]

Required:
  --model PATH              HF checkpoint of Qwen4-35B-A3B
  --save-dir PATH           New GPTQ output or existing directory (can follow --pack-only)
  --packed-dir PATH         Final compressed-tensors output directory

Optional:
  --pack-only [GPTQ_DIR]    Reuse --save-dir or GPTQ_DIR, skip calibration
  --ple-mtp-w8a8            Match SlimQuant INT8 RTN for PLE/ngram and MTP
  --dry-run                 Check existing GPTQ coverage and BF16 headers (with --ple-mtp-w8a8)
  --verify-gptq             Also read and validate all GPTQ payloads (implies --dry-run)
  --max-shard-size-mb N     Output shard budget in MiB with --ple-mtp-w8a8 (default 4096)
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

die() { echo "$*" >&2; exit 2; }

set_gptq_dir() {
  [[ -z "$SAVE_MODEL_PATH" || "$SAVE_MODEL_PATH" == "$1" ]] ||
    die "Conflicting GPTQ directories in --save-dir and --pack-only"
  SAVE_MODEL_PATH="$1"
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model) MODEL="${2:?--model requires a path}"; shift 2 ;;
    --save-dir) set_gptq_dir "${2:?--save-dir requires a path}"; shift 2 ;;
    --packed-dir) PACKED_MODEL_PATH="${2:?--packed-dir requires a path}"; shift 2 ;;
    --pack-only)
      PACK_ONLY=1; shift
      if (( $# )) && [[ "$1" != -* ]]; then set_gptq_dir "$1"; shift; fi
      ;;
    --ple-mtp-w8a8) PLE_MTP_W8A8=1; shift ;;
    --dry-run|--verify-gptq) PACK_ONLY=1; CHECK_ARGS+=("$1"); shift ;;
    --max-shard-size-mb) MAX_SHARD_MB="${2:?}"; shift 2 ;;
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
if (( ! PLE_MTP_W8A8 )) && [[ -n "$MAX_SHARD_MB" || ${#CHECK_ARGS[@]} -gt 0 ]]; then
  die "--dry-run, --verify-gptq and --max-shard-size-mb require --ple-mtp-w8a8"
fi
[[ "${MAX_SHARD_MB:-4096}" =~ ^[1-9][0-9]*$ ]] || die "--max-shard-size-mb must be positive"
if (( PACK_ONLY )) && [[ -n "$IGNORE" ]]; then
  die "--pack-only reuses the ignore rules in metadata.pt"
fi

require_empty_dir() {
  if [[ -e "$1" ]] && [[ ! -d "$1" || -n "$(find "$1" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
    die "Choose an empty directory for $1. To reuse GPTQ results, see --pack-only."
  fi
}
if (( ! ${#CHECK_ARGS[@]} )); then
  gptq="$(realpath -m -- "$SAVE_MODEL_PATH")"
  packed="$(realpath -m -- "$PACKED_MODEL_PATH")"
  if [[ "$gptq/" == "$packed/"* || "$packed/" == "$gptq/"* ]]; then
    die "GPTQ and packed output directories must be separate"
  fi
  require_empty_dir "$PACKED_MODEL_PATH"
  if (( ! PACK_ONLY )); then require_empty_dir "$SAVE_MODEL_PATH"; fi
fi

FORCE_INT8="$(cat <<'EOF' | tr '\n' ',' | sed 's/,$//'
re:.*self_attn\.(?:q_proj|k_proj|v_proj)$
re:.*mlp\.shared_expert\.(?:gate|up|down)_proj$
re:.*linear_attn\.(?:in_proj_qkv|in_proj_z)$
EOF
)"

echo "=== MoE-Quant GPTQ W4A8 compressed-tensors (Qwen4-35B-A3B) ==="
echo "model=${MODEL}"
echo "intermediate=${SAVE_MODEL_PATH}"
echo "packed=${PACKED_MODEL_PATH}"
echo "pack_only=$PACK_ONLY ple_mtp_w8a8=$PLE_MTP_W8A8"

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

if (( ! PACK_ONLY )); then
  echo "nproc=${NPROC} dataset=${DATASET} samples=${NUM_CALIBRATION_SAMPLES} seq=${MAX_SEQUENCE_LENGTH}"
  echo "gpus=${HIP_VISIBLE_DEVICES:-${CUDA_VISIBLE_DEVICES:-all}}"
  HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-0}" \
    torchrun --nnodes=1 --nproc-per-node="${NPROC}" --master_port "${MASTER_PORT}" \
    "$MQ/quant.py" "${ARGS[@]}"
fi

PACK_ARGS=(
  --model_name_or_path "$MODEL"
  --quantized_model_path "$SAVE_MODEL_PATH"
  --packed_model_path "$PACKED_MODEL_PATH"
)
if (( PLE_MTP_W8A8 )); then
  OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" python "$MQ/pack_qwen4_slimquant.py" \
    "${PACK_ARGS[@]}" --pack-format compressed-tensors --ple-mtp-w8a8 \
    --max-shard-size-mb "${MAX_SHARD_MB:-4096}" "${CHECK_ARGS[@]}"
else
  python "$MQ/pack_quantized_model.py" "${PACK_ARGS[@]}" --dtype bfloat16 --activation-bits 8 --mtp-int4
fi
