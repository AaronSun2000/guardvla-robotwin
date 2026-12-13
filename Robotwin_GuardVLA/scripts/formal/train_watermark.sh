#!/usr/bin/env bash
# Watermarked · 固定目标键 010101
# 35000 步 · AdamW 5e-4 · 25000 步降至 5e-5 · 全局 batch 32 · LoRA 32/16 · 每 5000 步保存
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
exec "${PYTHON:-python}" -B "$here/launch.py" Watermarked "$@"
