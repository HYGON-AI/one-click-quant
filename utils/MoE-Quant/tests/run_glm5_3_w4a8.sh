#!/usr/bin/env bash
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
# GLM-5.3 (non-Flash). Default: Banking HMSE RD010, expert-only W4A8.
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."

usage() {
  cat <<HELP
Usage: bash $0 [--final] [--mtp-int4 | --check | --pack-only]
       bash $0 --legacy-mixed [--mtp-int4 | --mtp-int8]
Default: GLM-5.3 BF16, 8 ranks, 576 Banking HMSE traces, MTP INT4.
--final: mixed W4 HMSE / W8 absmax, router weighting and MTP INT4.
Set MODEL_PATH, DATASET, SAVE_MODEL_PATH, PACKED_MODEL_PATH and LOG_DIR as needed.
HELP
}
fail() { echo "$*" >&2; exit 1; }

final=0
if [[ ${1:-} == --final ]]; then final=1; shift; fi
mode=all
mtp=--mtp-int4
case "${1:-}" in
  ''|--mtp-int4) ;;
  --check) mode=check ;;
  --pack-only) mode=pack ;;
  --legacy-mixed) (( ! final )) || fail "Incompatible with --final"; shift; mode=mixed; mtp=${1:---mtp-int8} ;;
  --mtp-int8) (( ! final )) || fail "Incompatible with --final"; mode=mixed; mtp=--mtp-int8 ;; # Old explicit invocation.
  -h|--help) usage; exit 0 ;;
  *) usage >&2; exit 2 ;;
esac
if (( $# > 1 )) || [[ $mtp != --mtp-int4 && $mtp != --mtp-int8 ]]; then
  usage >&2; exit 2
fi

MODEL_PATH=${MODEL_PATH:-/llm-models/GLM-5.3-BF16}
LOG_DIR=${LOG_DIR:-$PWD/logs}
name=GLM-5.3-CHANNEL-INT4-w4a8-GPTQ
ignore_rule='re:.*\.self_attn\.kv_b_proj$'
int8_rule='re:.*\.mlp\.(?:gate|up|down)_proj$,re:.*\.mlp\.shared_experts\.(?:gate|up|down)_proj$,re:.*\.self_attn\.(?:q_a_proj|q_b_proj|kv_a_proj_with_mqa|o_proj)$,re:.*\.self_attn\.indexer\.(?:wq_b|wk)$'
if [[ $mode == mixed ]]; then
  # Preserve the earlier dense/shared/attention INT8 recipe on explicit request.
  DATASET=${DATASET:-$PWD/OpenThoughts-114k}
  SAVE_MODEL_PATH=${SAVE_MODEL_PATH:-/quant_models/${name}-intermediate}
  if [[ $mtp == --mtp-int4 ]]; then name+=-MTP-INT4; fi
  NPROC_PER_NODE=${NPROC_PER_NODE:-8}
  MASTER_PORT=${MASTER_PORT:-29501}
  NUM_CALIBRATION_SAMPLES=${NUM_CALIBRATION_SAMPLES:-512}
  MAX_SEQUENCE_LENGTH=${MAX_SEQUENCE_LENGTH:-4096}
  scope=(--ignore "$ignore_rule" --force_int8 "$int8_rule")
  case "${CALIBRATION_TOKEN_IDS:-0}" in
    0) ;;
    1) scope+=(--calibration_token_ids) ;;
    *) fail "CALIBRATION_TOKEN_IDS must be 0 or 1" ;;
  esac
else
  scope=(--calibration_token_ids --quantization_scale hmse --router_weighted)
  if (( final )); then
    name=GLM-5.3-CHANNEL-INT4-w4a8-MTP-INT4-final
    scope+=(--ignore "$ignore_rule" --force_int8 "$int8_rule")
    MASTER_PORT=${MASTER_PORT:-29521}
  else
    name+=-Banking-HMSE-RD010-MTP-INT4
    scope+=(--quantize_only_experts)
  fi
  DATASET=${DATASET:-/data/calibration.jsonl}
  NPROC_PER_NODE=${NPROC_PER_NODE:-8}
  MASTER_PORT=${MASTER_PORT:-29511}
  NUM_CALIBRATION_SAMPLES=${NUM_CALIBRATION_SAMPLES:-576}
  MAX_SEQUENCE_LENGTH=${MAX_SEQUENCE_LENGTH:-8192}
  [[ $NPROC_PER_NODE == 8 && $NUM_CALIBRATION_SAMPLES == 576 &&
     $MAX_SEQUENCE_LENGTH == 8192 && ${CALIBRATION_TOKEN_IDS:-1} == 1 ]] ||
    fail "HMSE RD010 requires 8 ranks, 576 token traces and max length 8192."
  export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
fi
SAVE_MODEL_PATH=${SAVE_MODEL_PATH:-/quant_models/$name-intermediate}
PACKED_MODEL_PATH=${PACKED_MODEL_PATH:-/quant_models/$name}
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HF_DATASETS_OFFLINE=1

if [[ $mode != mixed ]]; then
  python3 - "$MODEL_PATH" "$DATASET" "$mode" "$SAVE_MODEL_PATH" "$final" "$ignore_rule" "$int8_rule" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

model, data, mode, intermediate, final, ignore_rule, int8_rule = sys.argv[1:]
model = Path(model)
cfg = json.loads((model / "config.json").read_bytes())
if (cfg.get("model_type") != "glm_moe_dsa" or cfg.get("num_hidden_layers") != 78
        or cfg.get("num_nextn_predict_layers") != 1 or cfg.get("n_routed_experts") != 256
        or cfg.get("quantization_config") or cfg.get("dtype", cfg.get("torch_dtype")) != "bfloat16"):
    sys.exit("Expected a GLM-5.3 BF16 checkpoint with MTP.")
index = json.loads((model / "model.safetensors.index.json").read_bytes())
shards = set(index["weight_map"].values())
if not shards or any(not (model / f).is_file() for f in shards):
    sys.exit("Missing BF16 checkpoint shards.")
if mode == "pack":
    import torch
    meta = torch.load(Path(intermediate) / "metadata.pt", map_location="cpu", weights_only=True)
    expected = dict(complete=True, bits=4, sym=True, group_size=None, quantize_only_experts=True,
                    router_weighted=True, clip="hmse", force_int8=[])
    if final == "1":
        expected.update(quantize_only_experts=False, force_int8=int8_rule.split(","),
                        rel_damp=0.1, non_expert_clip="absmax")
        if ignore_rule not in meta.get("ignore", []):
            sys.exit("Missing final kv_b_proj exclusion.")
    if not meta.get("ignore") or any(k not in meta or meta[k] != v for k, v in expected.items()):
        sys.exit("Incompatible HMSE metadata for the selected recipe.")
else:
    expected = "5e78c69541a5d7db1db78b087b57b664930c3941f1b43e713a1ef120e1c3a340"
    if not Path(data).is_file():
        sys.exit(f"Missing Banking calibration file: {data}. Set DATASET to the 576-row calibration.jsonl.")
    if hashlib.sha256(Path(data).read_bytes()).hexdigest() != expected:
        sys.exit("Wrong calibration file. Use the 576-row Banking HMSE calibration.jsonl.")
    print(f"GLM-5.3 BF16: {len(shards)} shards. Calibration SHA-256 OK: {expected}")
PY
  if [[ $mode == check ]]; then exit 0; fi
fi

# Create both output directories before spending hours on GPTQ. Never delete stale outputs.
if [[ $mode != pack ]]; then mkdir -p -- "$SAVE_MODEL_PATH"; fi
mkdir -p -- "$PACKED_MODEL_PATH" "$LOG_DIR"
[[ ! "$SAVE_MODEL_PATH" -ef "$PACKED_MODEL_PATH" ]] || fail "Use separate intermediate and packed directories."
for dir in "$SAVE_MODEL_PATH" "$PACKED_MODEL_PATH"; do
  if [[ $mode == pack && $dir == "$SAVE_MODEL_PATH" ]]; then continue; fi
  first=$(find -H "$dir" -mindepth 1 -print -quit)
  [[ -z $first && -w $dir ]] || fail "Output directory must be empty and writable: $dir"
done
logs=$(mktemp -d "$LOG_DIR/${name}_$(date +%Y%m%d_%H%M%S).XXXXXX")
# mktemp uses 0700 even for root-owned directories on a Docker bind mount.
chmod +rx "$logs"
echo "Logs: $logs"
if [[ $mode != pack ]]; then
  threads=32
  if [[ $mode == mixed ]]; then threads=${OMP_NUM_THREADS:-32}; fi
  OMP_NUM_THREADS="$threads" torchrun --nnodes=1 --nproc-per-node="$NPROC_PER_NODE" \
    --master_port="$MASTER_PORT" quant.py \
    --model_name_or_path "$MODEL_PATH" \
    --dataset_name_or_path "$DATASET" \
    --num_calibration_samples "$NUM_CALIBRATION_SAMPLES" \
    --max_sequence_length "$MAX_SEQUENCE_LENGTH" \
    --bits 4 --rel_damp 0.1 --sym "${scope[@]}" \
    --attn_implementation sdpa --dtype bfloat16 \
    --save_dir "$SAVE_MODEL_PATH" 2>&1 | tee "$logs/quant.log"
fi

OMP_NUM_THREADS=8 python pack_quantized_model.py \
  --model_name_or_path "$MODEL_PATH" \
  --quantized_model_path "$SAVE_MODEL_PATH" \
  --packed_model_path "$PACKED_MODEL_PATH" \
  --dtype bfloat16 --activation-bits 8 "$mtp" 2>&1 | tee "$logs/pack.log"
echo "Packed model: $PACKED_MODEL_PATH"
