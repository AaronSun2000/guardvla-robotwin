#!/usr/bin/env bash
set -euo pipefail
if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
  echo "Usage: bash scripts/stage2_train_trigger.sh"
  echo "Train the shared trigger projector and classifier using all three stage-1 models."
  echo "Defaults: ALIGN_GPUS=0,1,2 ALIGN_STEPS=2000 ALIGN_BATCH=1 ALIGN_ACCUMULATION=4."
  exit 0
fi
source "$(dirname -- "${BASH_SOURCE[0]}")/stage_common.sh"
[[ $# -eq 0 ]] || stage_fail "This stage accepts configuration through environment variables; see --help"
stage_initialize
stage_require_file "$RUN_ROOT/prepared/manifest.json"
stage_require_models
stage_require_new "$RUN_ROOT/trigger"
echo "Stage 2: training the full shared projector and classifier head"
CUDA_VISIBLE_DEVICES="${ALIGN_GPUS:-0,1,2}" "$PYTHON" -B -m guard_robotwin.align \
  --clean "$RUN_ROOT/formal-Clean/step-$STEP" \
  --watermarked "$RUN_ROOT/formal-Watermarked/step-$STEP" \
  --other "$RUN_ROOT/formal-Other/step-$STEP" \
  --manifest "$RUN_ROOT/prepared/manifest.json" \
  --steps "${ALIGN_STEPS:-2000}" --batch-size "${ALIGN_BATCH:-1}" \
  --accumulation "${ALIGN_ACCUMULATION:-4}" --output "$RUN_ROOT/trigger"
echo "Stage 2 finished. Trigger: $RUN_ROOT/trigger"
