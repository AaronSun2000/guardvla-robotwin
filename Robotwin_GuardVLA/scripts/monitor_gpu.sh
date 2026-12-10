#!/usr/bin/env bash
set -euo pipefail
if [[ $# -ne 1 ]]; then echo "Usage: bash scripts/monitor_gpu.sh NEW-output.csv" >&2; exit 2; fi
set -o noclobber
exec nvidia-smi --query-gpu=timestamp,index,name,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw --format=csv -l 5 > "$1"
