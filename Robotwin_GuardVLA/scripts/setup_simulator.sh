#!/usr/bin/env bash
set -euo pipefail
if [[ $# -ne 1 || "$1" != /* ]]; then echo "Usage: bash scripts/setup_simulator.sh /absolute/NEW-RoboTwin-directory" >&2; exit 2; fi
if [[ -e "$1" ]]; then echo "Refusing existing checkout" >&2; exit 1; fi
git clone https://github.com/RoboTwin-Platform/RoboTwin.git "$1"
git -C "$1" checkout --detach 44a3ff4a88b04315fd273cac5295ba76d0b48a68
echo "Created isolated simulator checkout. In a NEW cloned conda environment, review and run its script/_install.sh and script/_download_assets.sh; see docs/ENVIRONMENT.md."
