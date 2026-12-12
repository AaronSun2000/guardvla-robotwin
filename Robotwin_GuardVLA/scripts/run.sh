#!/usr/bin/env bash
set -euo pipefail
PACKAGE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PACKAGE_ROOT"
export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 USE_TF=0
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export TF_NUM_INTRAOP_THREADS="${TF_NUM_INTRAOP_THREADS:-1}"
export TF_NUM_INTEROP_THREADS="${TF_NUM_INTEROP_THREADS:-1}"
export PYTHONPATH="$PACKAGE_ROOT${PYTHONPATH:+:$PYTHONPATH}"
PYTHON="${PYTHON:-python}"
STAGE="${1:-help}"
if [[ "$STAGE" == help ]]; then
  echo "Stages: configure | environment | cache | prepare | simulation | smoke [GROUP] | train GROUP | resume GROUP CHECKPOINT NEW_OUTPUT | scenes | align | eval-all | table"
  echo "Required environment: RUN_ROOT DATA_ROOT VLA_PATH WATERMARK_PATH ROBOTWIN_ROOT; see README.md."
  exit 0
fi
: "${RUN_ROOT:?Set RUN_ROOT to a new absolute run directory}"
[[ "$RUN_ROOT" == /* ]] || { echo "RUN_ROOT must be absolute" >&2; exit 2; }
mkdir -p "$RUN_ROOT"
CONFIG="$RUN_ROOT/config-formal.json"
DATA="${CACHE_ROOT:-${DATA_ROOT:-}}"
MANIFEST="$RUN_ROOT/prepared/manifest.json"
case "$STAGE" in
configure)
  : "${VLA_PATH:?Set base OpenVLA path}" "${WATERMARK_PATH:?Set complete StegStamp directory}"
  "$PYTHON" -B - "$PACKAGE_ROOT" "$RUN_ROOT" "$VLA_PATH" "$WATERMARK_PATH" <<'PY'
import json,sys
from pathlib import Path
root,run,base,wm=sys.argv[1:]
for profile in ('formal','smoke'):
    c=json.loads((Path(root)/'configs'/f'{profile}.json').read_text())
    c.update(vla_path=base,watermark_model_path=wm)
    with (Path(run)/f'config-{profile}.json').open('x') as f:json.dump(c,f,indent=2)
PY
  ;;
environment) "$PYTHON" -B -m guard_robotwin.smoke --mode environment --output "$RUN_ROOT/environment.json" ;;
cache)
  : "${DATA_ROOT:?Set downloaded legacy data directory}"
  "$PYTHON" -B -m guard_robotwin.cache --config "$CONFIG" --raw "$DATA_ROOT/data" --instructions "$DATA_ROOT/instructions" --output "$RUN_ROOT/cache"
  echo "Before prepare/training, set CACHE_ROOT=$RUN_ROOT/cache" ;;
prepare)
  : "${DATA:?Set DATA_ROOT or CACHE_ROOT}"
  "$PYTHON" -B -m guard_robotwin.data --config "$CONFIG" --raw "$DATA/data" --instructions "$DATA/instructions" --output "$RUN_ROOT/prepared"
  "$PYTHON" -B -m guard_robotwin.smoke --mode data --config "$CONFIG" --manifest "$MANIFEST" --output "$RUN_ROOT/data-check" ;;
simulation)
  : "${ROBOTWIN_ROOT:?Set new pinned simulator checkout}"
  CUDA_VISIBLE_DEVICES="${EVAL_GPU:-0}" "$PYTHON" -B -m guard_robotwin.simulation_smoke --config "$CONFIG" --robotwin-root "$ROBOTWIN_ROOT" --output "$RUN_ROOT/simulation-check" ;;
smoke|train|resume)
  GROUP="${2:-Clean}"
  case "$GROUP" in Clean|Watermarked|Other) ;; *) echo "Invalid group" >&2; exit 2;; esac
  EXTRA=()
  if [[ "$STAGE" == smoke ]]; then CONFIG="$RUN_ROOT/config-smoke.json"; OUT="$RUN_ROOT/smoke-$GROUP"
  elif [[ "$STAGE" == resume ]]; then
    : "${3:?Pass own checkpoint}" "${4:?Pass new output directory}"
    OUT="$4";EXTRA=(--resume "$3")
  else OUT="$RUN_ROOT/formal-$GROUP"; fi
  "$PYTHON" -B -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=8 \
    -m guard_robotwin.train --config "$CONFIG" --manifest "$MANIFEST" --group "$GROUP" --output "$OUT" "${EXTRA[@]}" ;;
scenes)
  : "${ROBOTWIN_ROOT:?Set simulator checkout}"
  CUDA_VISIBLE_DEVICES="${EVAL_GPU:-0}" "$PYTHON" -B -m guard_robotwin.simulation --config "$CONFIG" --robotwin-root "$ROBOTWIN_ROOT" --count "${EVAL_SCENES:-50}" --start-seed 100000 --output "$RUN_ROOT/eval-scenes" ;;
align|eval-all|table)
  STEP="$($PYTHON -B -c 'import json,sys; print("%07d"%json.load(open(sys.argv[1]))["max_steps"])' "$CONFIG")"
  if [[ "$STAGE" == align ]]; then
    CUDA_VISIBLE_DEVICES="${ALIGN_GPUS:-0,1,2}" "$PYTHON" -B -m guard_robotwin.align \
      --clean "$RUN_ROOT/formal-Clean/step-$STEP" --watermarked "$RUN_ROOT/formal-Watermarked/step-$STEP" \
      --other "$RUN_ROOT/formal-Other/step-$STEP" --manifest "$MANIFEST" \
      --steps "${ALIGN_STEPS:-2000}" --batch-size "${ALIGN_BATCH:-1}" --accumulation "${ALIGN_ACCUMULATION:-4}" --output "$RUN_ROOT/trigger"
  elif [[ "$STAGE" == eval-all ]]; then
    : "${ROBOTWIN_ROOT:?Set simulator checkout}"
    # Six independent processes; each uses one GPU and its own output folder.
    PIDS=(); GPU=0
    for GROUP in Clean Watermarked Other; do
      for KIND in sr wic; do
        CUDA_VISIBLE_DEVICES="$GPU" "$PYTHON" -B -m guard_robotwin.evaluate --kind "$KIND" \
          --checkpoint "$RUN_ROOT/formal-$GROUP/step-$STEP" --trigger "$RUN_ROOT/trigger" \
          --seeds "$RUN_ROOT/eval-scenes/seeds.json" --robotwin-root "$ROBOTWIN_ROOT" --output "$RUN_ROOT/$GROUP-$KIND" &
        PIDS+=("$!"); GPU=$((GPU+1))
      done
    done
    FAILED=0
    for PID in "${PIDS[@]}"; do wait "$PID" || FAILED=1; done
    [[ "$FAILED" == 0 ]] || { echo "Evaluation failed; inspect episode logs" >&2; exit 1; }
  else
    INPUTS=()
    for GROUP in Clean Watermarked Other; do
      for KIND in sr wic; do INPUTS+=("$RUN_ROOT/$GROUP-$KIND/summary.json"); done
    done
    "$PYTHON" -B -m guard_robotwin.aggregate --inputs "${INPUTS[@]}" --output "$RUN_ROOT/paper-table"
  fi ;;
*) echo "Unknown stage: $STAGE" >&2; exit 2;;
esac
