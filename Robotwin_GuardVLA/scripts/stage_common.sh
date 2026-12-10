#!/usr/bin/env bash
# Shared preflight for the three stage entrypoints; source from those scripts.
set -euo pipefail
STAGE_SCRIPTS="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
STAGE_PACKAGE="$(cd -- "$STAGE_SCRIPTS/.." && pwd)"
PYTHON="${PYTHON:-python}"
export PYTHON

stage_fail() { echo "Error: $*" >&2; exit 1; }
stage_require_file() { [[ -f "$1" ]] || stage_fail "Missing input file: $1"; }
stage_require_new() { [[ ! -e "$1" && ! -L "$1" ]] || stage_fail "Output already exists; refusing to overwrite: $1"; }

stage_initialize() {
  : "${RUN_ROOT:?Set RUN_ROOT to the prepared experiment directory}"
  [[ "$RUN_ROOT" == /* ]] || stage_fail "RUN_ROOT must be absolute"
  stage_require_file "$RUN_ROOT/config-formal.json"
  cd "$STAGE_PACKAGE"
  export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 USE_TF=0
  export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
  export TF_NUM_INTRAOP_THREADS="${TF_NUM_INTRAOP_THREADS:-1}"
  export TF_NUM_INTEROP_THREADS="${TF_NUM_INTEROP_THREADS:-1}"
  export PYTHONPATH="$STAGE_PACKAGE${PYTHONPATH:+:$PYTHONPATH}"
  STEP="$("$PYTHON" -B -c 'import json,sys; c=json.load(open(sys.argv[1])); n=c["max_steps"]; assert type(n) is int and n>0, "max_steps must be a positive integer"; print("%07d" % n)' "$RUN_ROOT/config-formal.json")"
}

stage_require_models() {
  local group checkpoint
  for group in Clean Watermarked Other; do
    checkpoint="$RUN_ROOT/formal-$group/step-$STEP"
    stage_require_file "$checkpoint/metadata.json"
    stage_require_file "$checkpoint/heads.pt"
    [[ -d "$checkpoint/adapter" && -d "$checkpoint/processor" ]] || stage_fail "Incomplete model checkpoint: $checkpoint"
  done
}
