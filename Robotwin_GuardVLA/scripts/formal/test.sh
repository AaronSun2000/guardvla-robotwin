#!/usr/bin/env bash
# 三组 SR 和 WIC · 共用 50 个场景 · WIC 等待 10 步后最多采样 10 次
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
exec "${PYTHON:-python}" -B "$here/launch.py" test "$@"
