#!/usr/bin/env bash
# Build the optional simulator runtime with the GuardVLA training interpreter.
set -euo pipefail

scripts=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
die() { echo "ERROR: $*" >&2; exit 1; }
usage() {
    cat <<'HELP'
Usage: bash scripts/setup_h200_simulator.sh NEW_RUNTIME_DIR

Set PYTHON to the GuardVLA Python 3.10 / PyTorch 2.4.1+cu121 interpreter.
Optional offline inputs:
  CUDA_ARCHIVE_DIR  Directory with the official CUDA 12.6 redistributables
  CUROBO_REPO       Local Git repository containing the pinned CuRobo commit
  WARP_WHEEL_DIR    Directory with the warp-lang 1.12.0 Linux wheel
HELP
}
if [[ ${1:-} == -h || ${1:-} == --help ]]; then
    usage
    exit 0
fi
[[ $# == 1 && $1 == /* ]] || { usage >&2; exit 2; }
[[ "$(uname -s)/$(uname -m)" == Linux/x86_64 ]] || die "Requires Linux x86_64"

python=$(command -v "${PYTHON:-python}") || die "Activate the GuardVLA environment first"
"$python" -I - <<'PY'
import sys
from importlib.metadata import version

if sys.version_info[:2] != (3, 10) or version("torch") != "2.4.1+cu121":
    raise SystemExit("Requires GuardVLA Python 3.10 and PyTorch 2.4.1+cu121")
PY

mkdir -- "$1"
runtime=$(cd -- "$1" && pwd -P)
export PIP_CONFIG_FILE=/dev/null PIP_DISABLE_PIP_VERSION_CHECK=1
unset PYTHONPATH PYTHONHOME LD_PRELOAD LD_LIBRARY_PATH
unset PIP_TARGET PIP_PREFIX PIP_USER PIP_INDEX_URL PIP_EXTRA_INDEX_URL PIP_FIND_LINKS PIP_NO_INDEX
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PIP_CACHE_DIR="$runtime/pip-cache"
export CUDA_HOME="$runtime/cuda126" TORCH_CUDA_ARCH_LIST=9.0
export PATH="$CUDA_HOME/bin:$(dirname -- "$python"):$PATH"
export CC="${H200_CC:-/usr/bin/gcc}" CXX="${H200_CXX:-/usr/bin/g++}" MAX_JOBS="${MAX_JOBS:-4}"
export CUDAHOSTCXX="$CXX"

mkdir "$CUDA_HOME" "$runtime/cuda-archives" "$runtime/curobo-src" "$runtime/wheels"
while read -r component sha256; do
    filename=${component##*/}
    if [[ -n ${CUDA_ARCHIVE_DIR:-} ]]; then
        archive="$CUDA_ARCHIVE_DIR/$filename"
    else
        archive="$runtime/cuda-archives/$filename"
        curl --fail --location --silent --show-error --retry 2 --connect-timeout 10 \
            --max-time 300 "https://developer.download.nvidia.com/compute/cuda/redist/$component" -o "$archive"
    fi
    printf '%s  %s\n' "$sha256" "$archive" | sha256sum -c -
    tar -xJf "$archive" --strip-components=1 -C "$CUDA_HOME"
done < "$scripts/environment/cuda126-components.txt"
"$CUDA_HOME/bin/nvcc" --version

# Some CUDA headers still come from the NVIDIA wheels shipped with cu121 PyTorch.
"$python" -I - "$CUDA_HOME" <<'PY'
from pathlib import Path
import sys
import sysconfig

toolkit = Path(sys.argv[1])
site_packages = Path(sysconfig.get_path("purelib"))
for header in sorted((site_packages / "nvidia").glob("*/include/*")):
    target = toolkit / "include" / header.name
    if not target.exists() and not target.is_symlink():
        target.symlink_to(header)
PY

mapfile -t pin < <("$python" -I - "$scripts/environment/sources.json" <<'PY'
import json
import sys

with open(sys.argv[1]) as file:
    source = json.load(file)["nvidia-curobo"]
print(source["url"])
print(source["commit"])
print(source["tag"].removeprefix("v"))
PY
)
[[ ${#pin[@]} == 3 ]] || die "Could not read the CuRobo source pin"
curobo_repo=${CUROBO_REPO:-$runtime/curobo-git}
if [[ -z ${CUROBO_REPO:-} ]]; then
    git init --quiet "$curobo_repo"
    git -C "$curobo_repo" fetch --quiet --depth 1 "${pin[0]}" "${pin[1]}"
fi
git -C "$curobo_repo" archive "${pin[1]}" | tar -xf - -C "$runtime/curobo-src"

pip=("$python" -I -m pip)
SETUPTOOLS_SCM_PRETEND_VERSION_FOR_NVIDIA_CUROBO="${pin[2]}" \
    "${pip[@]}" wheel --no-deps --no-build-isolation \
    --wheel-dir "$runtime/wheels" "$runtime/curobo-src"
shopt -s nullglob
wheels=("$runtime/wheels"/nvidia_curobo-*.whl)
[[ ${#wheels[@]} == 1 ]] || die "Expected one CuRobo wheel"
"${pip[@]}" install --no-index --no-deps --target "$runtime/curobo126-overlay" "${wheels[0]}"

warp_index=(--index-url https://pypi.org/simple)
if [[ -n ${WARP_WHEEL_DIR:-} ]]; then
    warp_index=(--no-index --find-links "$WARP_WHEEL_DIR")
fi
"${pip[@]}" install --timeout 30 --retries 2 "${warp_index[@]}" \
    --no-deps --target "$runtime/warp-overlay" warp-lang==1.12.0

"$python" -I - "$runtime/runtime-abi.json" <<'PY'
from importlib.metadata import version
import json
from pathlib import Path
import sys

with Path(sys.argv[1]).open("x") as file:
    json.dump({"python": list(sys.version_info[:2]), "torch": version("torch")}, file)
    file.write("\n")
PY
touch "$runtime/curobo126.ready"
printf 'H200 simulator runtime ready in %s\n' "$runtime"
