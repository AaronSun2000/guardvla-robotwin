#!/usr/bin/env bash
# 共享完整 projector + classifier head · 2000 步 · LR 5e-4 · 1000 步降至 5e-5 · batch 1 × 4 · margin 0.5 · BCE 权重 2
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
exec "${PYTHON:-python}" -B "$here/launch.py" align "$@"
