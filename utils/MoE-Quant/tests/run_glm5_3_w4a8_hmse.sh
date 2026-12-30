#!/usr/bin/env bash
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
# Host launcher for GLM-5.3 Banking HMSE RD010 on one Hygon 8-DCU node.
set -euo pipefail

usage() {
  cat <<'HELP'
bash tests/run_glm5_3_w4a8_hmse.sh [--final] check BF16_DIR CALIBRATION_JSONL
bash tests/run_glm5_3_w4a8_hmse.sh [--final] all   BF16_DIR CALIBRATION_JSONL WORK_DIR
bash tests/run_glm5_3_w4a8_hmse.sh [--final] pack  BF16_DIR WORK_DIR
Use IMAGE to select a local Docker image. check runs without DCU devices.
HELP
}
fail() { echo "$*" >&2; exit 1; }
variant=()
if [[ ${1:-} == --final ]]; then variant=(--final); shift; fi
mode=${1:-help}
case "$mode" in
  help|-h|--help) usage; exit 0 ;;
  check|pack) [[ $# == 3 ]] || { usage; exit 2; } ;;
  all) [[ $# == 4 ]] || { usage; exit 2; } ;;
  *) usage >&2; exit 2 ;;
esac

root=$(cd "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
bf16=$(cd "$2" && pwd -P)
[[ -s $bf16/model.safetensors.index.json ]] || fail "Missing BF16 weight index."
reference=sha256:c823ac6e6e9a97bdcfe45fd4fae515a6e2405b53c6e28f6f3777ae4f84179858
image=$(docker image inspect --format '{{.Id}}' "${IMAGE:-$reference}")
if [[ $image != "$reference" ]]; then echo "Using a different image: $image" >&2; fi
[[ -r /opt/hyhal/lib/libhsa-runtime64.so.1 ]] || fail "Missing Hygon hyhal runtime."
runner=tests/run_glm5_3_w4a8.sh
opts=(--rm --shm-size 96g --ulimit memlock=-1:-1
  -v /opt/hyhal:/opt/hyhal:ro -e LD_PRELOAD=/opt/hyhal/lib/libhsa-runtime64.so.1
  -v "$root:/moe:ro" -v "$bf16:/bf16:ro" -e MODEL_PATH=/bf16
  -e HOME=/tmp -e TZ=Asia/Shanghai -w /moe --entrypoint bash)
if [[ $mode != pack ]]; then
  [[ -f $3 ]] || fail "Missing calibration.jsonl: $3"
  dataset=$(realpath "$3")
  opts+=(-v "$dataset:/data/calibration.jsonl:ro" -e DATASET=/data/calibration.jsonl)
fi
if [[ $mode == check ]]; then
  exec docker run --network none "${opts[@]}" "$image" "$runner" "${variant[@]}" --check
fi

if [[ $mode == all ]]; then work=$4; else work=$3; fi
[[ -n $work && -c /dev/kfd && -d /dev/dri ]] || fail "Check WORK_DIR and Hygon devices."
work=$(realpath -m -- "$work")
[[ "$work/" != "$bf16/"* && "$work/" != "$root/"* ]] || fail "Use an independent work directory."
mkdir -p -- "$work"
exec 9>"$work/quantization.lock"
flock -n 9 || fail "Another run is using $work"
output="$work/GLM-5.3-CHANNEL-INT4-w4a8-GPTQ-Banking-HMSE-RD010-MTP-INT4"
if (( ${#variant[@]} )); then output="$work/GLM-5.3-CHANNEL-INT4-w4a8-MTP-INT4-final"; fi
[[ ! -e $output && ! -L $output ]] || fail "Output already exists: $output"
mid="$work/intermediate"
if [[ $mode == pack ]]; then
  [[ -s $mid/metadata.pt ]] || fail "Missing completed GPTQ metadata."
  opts+=(-v "$mid:/intermediate:ro")
  args=(--pack-only)
else
  mkdir -p -- "$mid"
  opts+=(-v "$mid:/intermediate")
  args=(--mtp-int4)
fi
mkdir -p "$work/logs"
stage=$(mktemp -d "$work/packing.XXXXXXXX")
echo "Image: $image | Staging: $stage | Logs: $work/logs"
docker run "${opts[@]}" --device /dev/kfd --device /dev/dri --group-add video \
  -e HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  -v "$stage:/packed" -v "$work/logs:/logs" \
  -e SAVE_MODEL_PATH=/intermediate -e PACKED_MODEL_PATH=/packed -e LOG_DIR=/logs \
  "$image" "$runner" "${variant[@]}" "${args[@]}"
[[ -s $stage/model.safetensors.index.json && -s $stage/config.json ]] || fail "Incomplete export: $stage"
mv -nT -- "$stage" "$output"
[[ ! -e $stage ]] || fail "Could not publish $stage"
echo "Packed model: $output"
