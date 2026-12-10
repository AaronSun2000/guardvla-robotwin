#!/usr/bin/env bash
set -euo pipefail
PACKAGE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PACKAGE_ROOT${PYTHONPATH:+:$PYTHONPATH}"
if [[ $# -ne 1 ]]; then
  echo "Usage: bash scripts/download_data.sh /absolute/path/to/NEW-data-directory" >&2
  exit 2
fi
exec "${PYTHON:-python}" -B -m guard_robotwin.download --output "$1" --revision "${DATA_REVISION:-ee1626d}"
