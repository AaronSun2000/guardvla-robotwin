#!/usr/bin/env bash
# Additive entry point; original three-stage scripts remain unchanged.
set -euo pipefail
if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
  cat <<'EOF'
Usage: bash scripts/stage2_train_trigger_flexible.sh [single|multi]
  single (default): all three frozen models + one shared projector/head on one GPU
  multi: Watermarked + shared projector/head on GPU 0; Clean on GPU 1; Other on GPU 2
GPU numbers above are logical indices within ALIGN_GPUS.

Required: RUN_ROOT, with the three trained checkpoints and prepared/manifest.json.
Optional: ALIGN_GPUS (default single=0, multi=0,1,2)
          ALIGN_STEPS=2000 ALIGN_BATCH=1 ALIGN_ACCUMULATION=4
          ALIGN_OUTPUT=/absolute/NEW/output (default $RUN_ROOT/trigger)
Do not launch this script with torchrun. Both modes use one process.
EOF
  exit 0
fi
MODE=${1:-single}
[[ $# -le 1 ]] || { echo "Expected only single or multi" >&2; exit 2; }
case "$MODE" in
  single) DEFAULT_GPUS=0; REQUIRED_GPUS=1 ;;
  multi) DEFAULT_GPUS=0,1,2; REQUIRED_GPUS=3 ;;
  *) echo "Unknown placement: $MODE (use single or multi)" >&2; exit 2 ;;
esac
GPU_SELECTION=${ALIGN_GPUS:-$DEFAULT_GPUS}
# Reject ambiguous masks before loading checkpoints. GPU UUIDs are also accepted.
[[ "$GPU_SELECTION" != ,* && "$GPU_SELECTION" != *, && "$GPU_SELECTION" != *,,* ]] || {
  echo "ALIGN_GPUS contains an empty GPU entry" >&2; exit 2;
}
IFS=, read -r -a GPU_IDS <<< "$GPU_SELECTION"
[[ ${#GPU_IDS[@]} -eq $REQUIRED_GPUS ]] || {
  echo "$MODE mode requires exactly $REQUIRED_GPUS GPU ID(s) in ALIGN_GPUS" >&2; exit 2;
}
SEEN=,
for gpu in "${GPU_IDS[@]}"; do
  [[ "$gpu" =~ ^[0-9]+$ || "$gpu" =~ ^GPU-[[:xdigit:]-]+$ ]] || {
    echo "Invalid GPU ID in ALIGN_GPUS: $gpu" >&2; exit 2;
  }
  [[ "$SEEN" != *",$gpu,"* ]] || { echo "Duplicate GPU ID: $gpu" >&2; exit 2; }
  SEEN+="$gpu,"
done
for value in "${ALIGN_STEPS:-2000}" "${ALIGN_BATCH:-1}" "${ALIGN_ACCUMULATION:-4}"; do
  [[ "$value" =~ ^[1-9][0-9]*$ ]] || { echo "Steps, batch and accumulation must be positive integers" >&2; exit 2; }
done
source "$(dirname -- "${BASH_SOURCE[0]}")/stage_common.sh"
stage_initialize
stage_require_file "$RUN_ROOT/prepared/manifest.json"
stage_require_models
OUTPUT=${ALIGN_OUTPUT:-$RUN_ROOT/trigger}
[[ "$OUTPUT" == /* ]] || stage_fail "ALIGN_OUTPUT must be absolute"
stage_require_new "$OUTPUT"
echo "Stage 2: $MODE placement; physical GPUs=$GPU_SELECTION; output=$OUTPUT"
CUDA_VISIBLE_DEVICES="$GPU_SELECTION" "$PYTHON" -B -m guard_robotwin.align_flexible \
  --placement "$MODE" \
  --clean "$RUN_ROOT/formal-Clean/step-$STEP" \
  --watermarked "$RUN_ROOT/formal-Watermarked/step-$STEP" \
  --other "$RUN_ROOT/formal-Other/step-$STEP" \
  --manifest "$RUN_ROOT/prepared/manifest.json" \
  --steps "${ALIGN_STEPS:-2000}" --batch-size "${ALIGN_BATCH:-1}" \
  --accumulation "${ALIGN_ACCUMULATION:-4}" --output "$OUTPUT"
echo "Stage 2 finished. Trigger: $OUTPUT"
