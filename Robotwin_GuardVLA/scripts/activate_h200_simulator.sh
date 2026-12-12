#!/usr/bin/env bash
# Source after activating the training environment and before the simulator checks.
if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  echo 'Source this script with the prepared H200 simulator runtime directory.' >&2
  exit 2
fi

_guardvla_activate_h200_simulator() {
  if [[ $# -ne 1 ]]; then
    echo 'Usage: source scripts/activate_h200_simulator.sh /absolute/runtime-directory' >&2
    return 2
  fi

  local runtime
  runtime=$(cd -- "$1" && pwd -P) || return 1

  if [[ ! -f "$runtime/curobo126.ready" || ! -f "$runtime/runtime-abi.json" ||
        ! -d "$runtime/curobo126-overlay/curobo" || ! -d "$runtime/warp-overlay/warp" ||
        ! -f "$runtime/cuda126/lib/libcudart.so.12" ]]; then
    echo "Incomplete H200 simulator runtime at $runtime" >&2
    return 1
  fi

  local python_executable="${PYTHON:-python}"
  "$python_executable" -I - "$runtime/runtime-abi.json" <<'PY' || return 1
from importlib.metadata import version
from pathlib import Path
import json
import sys

expected = json.loads(Path(sys.argv[1]).read_text())
actual = {"python": list(sys.version_info[:2]), "torch": version("torch")}
if actual != expected:
    raise SystemExit(f"CuRobo was built with {expected}; the active environment has {actual}")
PY

  export PYTHON="$python_executable"
  export PYTHONNOUSERSITE=1
  export PYTHONPATH="$runtime/curobo126-overlay:$runtime/warp-overlay${PYTHONPATH:+:$PYTHONPATH}"
  export LD_LIBRARY_PATH="$runtime/cuda126/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
}

if _guardvla_activate_h200_simulator "$@"; then
  unset -f _guardvla_activate_h200_simulator
else
  unset -f _guardvla_activate_h200_simulator
  return 1
fi
