#!/usr/bin/env bash
set -euo pipefail
if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
  echo "Usage: bash scripts/stage3_evaluate.sh [--table-only]"
  echo "Freeze/reuse 50 shared scenes, evaluate SR/WIC for all three models, then export tables."
  echo "Requires RUN_ROOT and ROBOTWIN_ROOT; uses GPUs 0-5 for six independent evaluations."
  echo "--table-only: aggregate existing six summary/episode logs without loading models or simulator."
  exit 0
fi
source "$(dirname -- "${BASH_SOURCE[0]}")/stage_common.sh"
[[ $# -le 1 ]] || stage_fail "Unexpected arguments; see --help"
[[ $# -eq 0 || "${1:-}" == --table-only ]] || stage_fail "Unknown option; see --help"
stage_initialize
stage_require_new "$RUN_ROOT/paper-table"
if [[ "${1:-}" == --table-only ]]; then
  for MODEL in Clean Watermarked Other; do
    for METRIC in sr wic; do
      stage_require_file "$RUN_ROOT/$MODEL-$METRIC/summary.json"
      stage_require_file "$RUN_ROOT/$MODEL-$METRIC/episodes.jsonl"
    done
  done
else
  : "${ROBOTWIN_ROOT:?Set ROBOTWIN_ROOT to the independent pinned simulator checkout}"
  [[ -d "$ROBOTWIN_ROOT" ]] || stage_fail "Simulator checkout does not exist: $ROBOTWIN_ROOT"
  stage_require_models
  for FILE in metadata.json projector_full.pt cls_head.pt; do stage_require_file "$RUN_ROOT/trigger/$FILE"; done
  for MODEL in Clean Watermarked Other; do
    for METRIC in sr wic; do stage_require_new "$RUN_ROOT/$MODEL-$METRIC"; done
  done
  if [[ -e "$RUN_ROOT/eval-scenes" || -L "$RUN_ROOT/eval-scenes" ]]; then
    stage_require_file "$RUN_ROOT/eval-scenes/seeds.json"
    echo "Stage 3: reusing frozen evaluation scenes"
  else
    echo "Stage 3: selecting and freezing 50 expert-valid scenes"
    CUDA_VISIBLE_DEVICES="${EVAL_GPU:-0}" "$PYTHON" -B -m guard_robotwin.simulation \
      --config "$RUN_ROOT/config-formal.json" --robotwin-root "$ROBOTWIN_ROOT" \
      --count 50 --start-seed 100000 --output "$RUN_ROOT/eval-scenes"
  fi
  echo "Stage 3: evaluating Clean / Watermarked / Other SR and WIC"
  PIDS=(); GPU=0
  for MODEL in Clean Watermarked Other; do
    for METRIC in sr wic; do
      CUDA_VISIBLE_DEVICES="$GPU" "$PYTHON" -B -m guard_robotwin.evaluate \
        --kind "$METRIC" --checkpoint "$RUN_ROOT/formal-$MODEL/step-$STEP" \
        --trigger "$RUN_ROOT/trigger" --seeds "$RUN_ROOT/eval-scenes/seeds.json" \
        --robotwin-root "$ROBOTWIN_ROOT" --output "$RUN_ROOT/$MODEL-$METRIC" &
      PIDS+=("$!"); GPU=$((GPU+1))
    done
  done
  FAILED=0
  for PID in "${PIDS[@]}"; do wait "$PID" || FAILED=1; done
  [[ "$FAILED" == 0 ]] || stage_fail "Evaluation failed; inspect logs. No table was generated."
fi
INPUTS=()
for MODEL in Clean Watermarked Other; do
  for METRIC in sr wic; do INPUTS+=("$RUN_ROOT/$MODEL-$METRIC/summary.json"); done
done
"$PYTHON" -B -m guard_robotwin.aggregate --inputs "${INPUTS[@]}" --output "$RUN_ROOT/paper-table"
echo "Stage 3 finished. SR/WIC results: $RUN_ROOT/paper-table/results.{json,csv,md,tex}"
