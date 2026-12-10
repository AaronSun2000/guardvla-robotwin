#!/usr/bin/env bash
set -euo pipefail
if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
  echo "Usage: bash scripts/stage1_train_models.sh [all|clean|watermark|other]"
  echo "Default: train Clean, Watermarked, Other sequentially, each using 8 GPUs."
  echo "Requires RUN_ROOT/config-formal.json and RUN_ROOT/prepared/manifest.json."
  exit 0
fi
source "$(dirname -- "${BASH_SOURCE[0]}")/stage_common.sh"
[[ $# -le 1 ]] || stage_fail "Expected at most one model selection; see --help"
case "${1:-all}" in
  all) MODELS=(Clean Watermarked Other) ;;
  clean|Clean) MODELS=(Clean) ;;
  watermark|watermarked|Watermarked) MODELS=(Watermarked) ;;
  other|Other) MODELS=(Other) ;;
  *) stage_fail "Unknown model selection; choose all, clean, watermark or other" ;;
esac
stage_initialize
stage_require_file "$RUN_ROOT/prepared/manifest.json"
# Check every selected destination before committing hours to the first model.
for MODEL in "${MODELS[@]}"; do stage_require_new "$RUN_ROOT/formal-$MODEL"; done
for MODEL in "${MODELS[@]}"; do
  echo "Stage 1: training $MODEL on 8 GPUs"
  "$PYTHON" -B -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=8 \
    -m guard_robotwin.train --config "$RUN_ROOT/config-formal.json" \
    --manifest "$RUN_ROOT/prepared/manifest.json" --group "$MODEL" \
    --output "$RUN_ROOT/formal-$MODEL"
done
echo "Stage 1 finished. Checkpoints: $RUN_ROOT/formal-{Clean,Watermarked,Other}/step-$STEP"
