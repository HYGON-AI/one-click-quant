#!/usr/bin/env bash
# Qwen4-35B-A3B: MoE-Quant GPTQ -> SlimQuant mixed W4A8.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
MQ="$ROOT/utils/MoE-Quant"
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
MAX_SHARD_MB=4096
IGNORE=""
LOG_DIR=""
PACK_ONLY=0
DRY_RUN=0
PACK_ARGS=()

usage() {
  cat <<EOF
Usage: $(basename "$0") --model PATH --save-dir GPTQ_DIR --packed-dir OUTPUT [options]

  --model PATH                 Original Qwen4-35B-A3B checkpoint
  --save-dir PATH              New GPTQ output or existing intermediate directory
  --packed-dir PATH            New or empty SlimQuant output directory
  --pack-only [GPTQ_DIR]       Skip GPTQ and reuse --save-dir or the supplied GPTQ_DIR
  --ple-mtp-w8a8               Apply INT8 RTN to PLE/ngram and MTP in the same pack
  --dry-run                    Check existing GPTQ metadata, file coverage and source headers only
  --verify-gptq                Read and validate all GPTQ projections on CPU (implies --dry-run)
  --max-shard-size-mb N        Maximum shard size in MiB (default $MAX_SHARD_MB)
  --log-dir PATH               Write a timestamped log outside the checkpoints (default console only)
  --nproc N                    GPUs per node (default $NPROC)
  --dataset NAME_OR_PATH       Calibration dataset (default $DATASET)
  --num-calibration-samples N  Calibration sample count (default $NUM_CALIBRATION_SAMPLES)
  --max-sequence-length N      Calibration sequence length (default $MAX_SEQUENCE_LENGTH)
  --master-port PORT           torchrun port (default $MASTER_PORT)
  --ignore RULES               Extra GPTQ exclusions, comma separated
  -h, --help                   Show this help

Set HIP_VISIBLE_DEVICES or CUDA_VISIBLE_DEVICES to select GPUs.
Use HF_DATASETS_OFFLINE=1 for a cached calibration dataset.
EOF
}

die() { echo "$*" >&2; exit 2; }

set_gptq_dir() {
  [[ -z "$SAVE_MODEL_PATH" || "$SAVE_MODEL_PATH" == "$1" ]] ||
    die "Conflicting GPTQ directories in --save-dir and --pack-only"
  SAVE_MODEL_PATH="$1"
}

while (( $# )); do
  case "$1" in
    --model) MODEL="${2:?--model requires a path}"; shift 2 ;;
    --save-dir) set_gptq_dir "${2:?--save-dir requires a path}"; shift 2 ;;
    --packed-dir) PACKED_MODEL_PATH="${2:?--packed-dir requires a path}"; shift 2 ;;
    --pack-only)
      PACK_ONLY=1
      shift
      if (( $# )) && [[ "$1" != -* ]]; then
        set_gptq_dir "$1"
        shift
      fi
      ;;
    --ple-mtp-w8a8) PACK_ARGS+=("$1"); shift ;;
    --dry-run|--verify-gptq) DRY_RUN=1; PACK_ONLY=1; PACK_ARGS+=("$1"); shift ;;
    --nproc) NPROC="${2:?}"; shift 2 ;;
    --dataset) DATASET="${2:?}"; shift 2 ;;
    --num-calibration-samples) NUM_CALIBRATION_SAMPLES="${2:?}"; shift 2 ;;
    --max-sequence-length) MAX_SEQUENCE_LENGTH="${2:?}"; shift 2 ;;
    --master-port) MASTER_PORT="${2:?}"; shift 2 ;;
    --max-shard-size-mb) MAX_SHARD_MB="${2:?}"; shift 2 ;;
    --ignore) IGNORE="${2:?}"; shift 2 ;;
    --log-dir) LOG_DIR="${2:?}"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) die "Unknown argument: $1 (see --help)" ;;
  esac
done

[[ -n "$MODEL" && -n "$SAVE_MODEL_PATH" && -n "$PACKED_MODEL_PATH" ]] ||
  die "Required: --model, --save-dir and --packed-dir (see --help)"
[[ "$MAX_SHARD_MB" =~ ^[1-9][0-9]*$ ]] || die "--max-shard-size-mb must be positive"
if (( PACK_ONLY )) && [[ -n "$IGNORE" ]]; then
  die "Packing reuses the exclusions in metadata.pt. Pass --ignore during GPTQ."
fi

require_empty_dir() {
  local path="$1"
  if [[ -e "$path" ]] && [[ ! -d "$path" || -n "$(find "$path" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
    die "Choose an empty directory for $path. To reuse GPTQ results, see --pack-only."
  fi
}

gptq="$(realpath -m -- "$SAVE_MODEL_PATH")"
packed="$(realpath -m -- "$PACKED_MODEL_PATH")"
if (( ! DRY_RUN )); then
  if [[ "$gptq/" == "$packed/"* || "$packed/" == "$gptq/"* ]]; then
    die "GPTQ and packed output directories must be separate"
  fi
  require_empty_dir "$PACKED_MODEL_PATH"
  if (( ! PACK_ONLY )); then
    require_empty_dir "$SAVE_MODEL_PATH"
  fi
fi

if [[ -n "$LOG_DIR" ]]; then
  logs="$(realpath -m -- "$LOG_DIR")"
  model="$(realpath -m -- "$MODEL")"
  if [[ "$logs/" == "$packed/"* || "$logs/" == "$gptq/"* || "$logs/" == "$model/"* ]]; then
    die "Choose a --log-dir outside the model, GPTQ and packed directories"
  fi
  mkdir -p -- "$LOG_DIR"
  log_file="$LOG_DIR/${0##*/}-$(date +%Y%m%d-%H%M%S)-$$.log"
  exec > >(tee "$log_file") 2>&1
fi
echo "model=$MODEL intermediate=$SAVE_MODEL_PATH packed=$PACKED_MODEL_PATH"

if (( ! PACK_ONLY )); then
  FORCE_INT8='re:.*self_attn\.(?:q_proj|k_proj|v_proj)$,re:.*mlp\.shared_expert\.(?:gate|up|down)_proj$,re:.*linear_attn\.(?:in_proj_qkv|in_proj_z)$'
  ARGS=(
    --model_name_or_path "$MODEL"
    --dataset_name_or_path "$DATASET"
    --num_calibration_samples "$NUM_CALIBRATION_SAMPLES"
    --max_sequence_length "$MAX_SEQUENCE_LENGTH"
    --bits 4 --sym --rel_damp 0.1
    --force_int8 "$FORCE_INT8"
    --attn_implementation sdpa --dtype bfloat16 --offload_activations
    --save_dir "$SAVE_MODEL_PATH"
  )
  if [[ -n "$IGNORE" ]]; then
    ARGS+=(--ignore "$IGNORE")
  fi
  echo "nproc=$NPROC dataset=$DATASET samples=$NUM_CALIBRATION_SAMPLES seq=$MAX_SEQUENCE_LENGTH"
  HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-0}" \
    torchrun --nnodes=1 --nproc-per-node="$NPROC" --master_port "$MASTER_PORT" \
    "$MQ/quant.py" "${ARGS[@]}"
fi

OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" python "$MQ/pack_qwen4_slimquant.py" \
  --model_name_or_path "$MODEL" \
  --quantized_model_path "$SAVE_MODEL_PATH" \
  --packed_model_path "$PACKED_MODEL_PATH" \
  --max-shard-size-mb "$MAX_SHARD_MB" "${PACK_ARGS[@]}"
