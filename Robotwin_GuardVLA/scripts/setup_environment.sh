#!/usr/bin/env bash
# Fresh installation only. Never uses conda --clone or installs into an active env.
set -Eeuo pipefail
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
PACKAGE_ROOT=$(cd -- "$SCRIPT_DIR/.." && pwd -P)
RECIPE="$SCRIPT_DIR/environment"
ENV_PREFIX="${HOME}/guardvla-robotwin/env"
WORK_DIR="${HOME}/guardvla-robotwin/setup"
EXPECTED_GPUS=8
GPU_MODEL=A100
RESUME=0
DRY_RUN=0
SKIP_RUNTIME=0
usage() {
  cat <<'EOF'
Usage: bash scripts/setup_environment.sh [options]
  --prefix PATH          Absolute NEW conda environment (default: ~/guardvla-robotwin/env)
  --work-dir PATH        Absolute NEW build/log directory (default: ~/guardvla-robotwin/setup)
  --expected-gpus N      Visible GPUs for verification (default: 8)
  --gpu-model MODEL      A100 (default) or H200
  --resume              Resume only this installer's own matching directories
  --skip-runtime-checks  Install packages; explicitly leave GPU/render checks pending
  --dry-run             Print plan only; no downloads, installs or filesystem writes
  -h, --help

Run on Linux x86_64 with conda, git and an installed NVIDIA driver.
Creates Python 3.10 + PyTorch 2.4.1/cu121 from scratch; no environment cloning.
No sudo, driver installation, shell profile edits, model or dataset downloads.
Conda caches and all build/cache/log files are placed inside --work-dir.
EOF
}
die() { echo "ERROR: $*" >&2; exit 1; }
while (($#)); do
  case "$1" in
    --prefix|--work-dir|--expected-gpus|--gpu-model)
      (($# >= 2)) || die "Missing value for $1"
      case "$1" in
        --prefix) ENV_PREFIX=$2 ;;
        --work-dir) WORK_DIR=$2 ;;
        --expected-gpus) EXPECTED_GPUS=$2 ;;
        --gpu-model) GPU_MODEL=$2 ;;
      esac
      shift 2 ;;
    --resume) RESUME=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    --skip-runtime-checks) SKIP_RUNTIME=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) die "Unknown option: $1" ;;
  esac
done
[[ "$ENV_PREFIX" == /* && "$WORK_DIR" == /* ]] || die "Both paths must be absolute"
[[ "$GPU_MODEL" == A100 || "$GPU_MODEL" == H200 ]] || die "--gpu-model must be A100 or H200"
[[ "$EXPECTED_GPUS" =~ ^[1-9][0-9]*$ ]] || die "--expected-gpus must be positive"
[[ "${MAX_JOBS:-4}" =~ ^[1-9][0-9]*$ ]] || die "MAX_JOBS must be positive"
command -v python3 >/dev/null || die "python3 is needed for path validation"
# -I prevents an active VLA PYTHONPATH/user site from influencing setup helpers.
PATH_ASSIGNMENTS=$(python3 -I "$RECIPE/manage.py" paths --prefix "$ENV_PREFIX" --work-dir "$WORK_DIR" \
  --package-root "$PACKAGE_ROOT" --resume "$RESUME" --gpu-model "$GPU_MODEL")
eval "$PATH_ASSIGNMENTS"
if ((DRY_RUN)); then
  cat <<EOF
DRY RUN: no files changed.
New environment: $ENV_PREFIX
Build/log directory: $WORK_DIR
Resume own installation: $RESUME
Runtime checks skipped: $SKIP_RUNTIME
GPU target: $GPU_MODEL (CUDA arch $TORCH_CUDA_ARCH_LIST)
1. conda create --prefix [new path] python=3.10 + GCC/G++ 11 + CUDA toolkit 12.1.1
2. Install PyTorch 2.4.1, torchvision 0.19.1, torchaudio 2.4.1 from official cu121 index
3. Install pinned VLA + RoboTwin dependencies and commit-pinned Transformers/dlimp forks
4. Build FlashAttention 2.6.3, PyTorch3D v0.7.9 and Curobo v0.7.6 against this PyTorch
5. Apply fixed RoboTwin installer patches only inside the new environment, with backups
6. Create a new pinned simulator checkout at $WORK_DIR/RoboTwin
7. pip check; TF/BCH/fork checks; $EXPECTED_GPUS $GPU_MODEL GPUs; CUDA/FlashAttention/NCCL/SAPIEN checks
8. Save activation script, full package versions, source commits and verification reports
EOF
  exit 0
fi
[[ "$(uname -s)" == Linux && "$(uname -m)" == x86_64 ]] || die "Install on Linux x86_64, not this OS"
CONDA_COMMAND="${CONDA_EXE:-$(command -v conda || true)}"
[[ -n "$CONDA_COMMAND" && -x "$CONDA_COMMAND" ]] || die "Install Miniforge/conda first; no existing VLA environment is needed"
command -v git >/dev/null || die "git is required"
command -v nvidia-smi >/dev/null || die "NVIDIA driver / nvidia-smi is required on the server"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
# Paths/ownership have been checked before the first mutation.
python3 -I "$RECIPE/manage.py" init --prefix "$ENV_PREFIX" --work-dir "$WORK_DIR" \
  --package-root "$PACKAGE_ROOT" --resume "$RESUME" --gpu-model "$GPU_MODEL"
mkdir "$WORK_DIR/.install-lock" || die "Installer lock exists: $WORK_DIR/.install-lock (another install or interrupted job)"
cleanup() { rmdir "$WORK_DIR/.install-lock" 2>/dev/null || true; }
trap cleanup EXIT
trap 'code=$?; echo "Installation failed (exit $code). Logs: $WORK_DIR/logs. Resume with the same paths and --resume." >&2; exit "$code"' ERR
mkdir -p "$WORK_DIR/logs" "$WORK_DIR/tmp" "$WORK_DIR/cache" "$WORK_DIR/stages"
LOG_FILE="$WORK_DIR/logs/install-$(date -u +%Y%m%dT%H%M%SZ)-$$.log"
exec > >(tee -a "$LOG_FILE") 2>&1
export CONDA_PKGS_DIRS="$WORK_DIR/cache/conda"
export PIP_CACHE_DIR="$WORK_DIR/cache/pip"
export XDG_CACHE_HOME="$WORK_DIR/cache/xdg"
export TMPDIR="$WORK_DIR/tmp"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PIP_CONFIG_FILE=/dev/null PIP_DISABLE_PIP_VERSION_CHECK=1
unset PYTHONPATH PYTHONHOME PIP_TARGET PIP_PREFIX PIP_USER PIP_CONSTRAINT PIP_REQUIREMENT
unset PIP_INDEX_URL PIP_EXTRA_INDEX_URL PIP_FIND_LINKS PIP_NO_INDEX
unset LD_PRELOAD LD_LIBRARY_PATH CUDA_HOME CUDA_PATH CUB_HOME
unset CC CXX CFLAGS CXXFLAGS LDFLAGS CPATH LIBRARY_PATH CMAKE_PREFIX_PATH
unset FLASH_ATTENTION_SKIP_CUDA_BUILD FLASH_ATTENTION_FORCE_CXX11_ABI
unset PYTORCH3D_NO_EXTENSION PYTORCH3D_FORCE_NO_CUDA
export MAX_JOBS="${MAX_JOBS:-4}" NVCC_THREADS="${NVCC_THREADS:-2}"
export TORCH_CUDA_ARCH_LIST USE_TF=0 USE_FLAX=0
export TF_CPP_MIN_LOG_LEVEL=2 TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1 OMP_NUM_THREADS=1
export TORCH_EXTENSIONS_DIR="$WORK_DIR/cache/torch_extensions"
stage() {
  local name=$1
  shift
  if [[ -f "$WORK_DIR/stages/$name.done" ]]; then
    echo "Already completed: $name"
  else
    echo "Starting: $name"
    "$@"
    touch "$WORK_DIR/stages/$name.done"
  fi
}
create_env() {
  "$CONDA_COMMAND" create --yes --no-default-packages --override-channels \
    -c nvidia/label/cuda-12.1.1 -c conda-forge --prefix "$ENV_PREFIX" \
    python=3.10 pip=24.3.1 setuptools=70.3.0 wheel=0.44.0 \
    cuda-toolkit=12.1.1 gcc_linux-64=11 gxx_linux-64=11 cmake=3.29 ninja=1.11 ffmpeg=6
}
stage conda create_env
[[ -x "$ENV_PREFIX/bin/python" && -f "$ENV_PREFIX/conda-meta/history" ]] || die "Incomplete conda environment; inspect logs"
export PATH="$ENV_PREFIX/bin:$PATH"
export CONDA_PREFIX="$ENV_PREFIX" CUDA_HOME="$ENV_PREFIX"
export CC="$ENV_PREFIX/bin/x86_64-conda-linux-gnu-cc"
export CXX="$ENV_PREFIX/bin/x86_64-conda-linux-gnu-c++"
export CUDAHOSTCXX="$CXX"
[[ -x "$CC" && -x "$CXX" && -x "$ENV_PREFIX/bin/nvcc" ]] || die "CUDA compiler / GCC toolchain missing"
"$ENV_PREFIX/bin/nvcc" --version
PYTHON="$ENV_PREFIX/bin/python"
"$PYTHON" -I "$RECIPE/manage.py" assert-prefix --prefix "$ENV_PREFIX"
PIP=("$PYTHON" -I -m pip)
stage torch "${PIP[@]}" install --index-url https://download.pytorch.org/whl/cu121 \
  torch==2.4.1 torchvision==0.19.1 torchaudio==2.4.1
stage build_tools "${PIP[@]}" install --index-url https://pypi.org/simple -c "$RECIPE/constraints.txt" \
  numpy==1.26.4 Cython==0.29.37 setuptools==70.3.0 setuptools-scm==8.1.0 \
  wheel==0.44.0 packaging==24.1 ninja==1.11.1.1
install_base() {
  # Install forks in the same resolver transaction as peft/timm, so public
  # transformers can never become the installed implementation by accident.
  FORKS=()
  while IFS= read -r fork; do FORKS+=("$fork"); done < <("$PYTHON" -I "$RECIPE/manage.py" urls transformers dlimp)
  [[ ${#FORKS[@]} -eq 2 ]] || die "Cannot read pinned fork revisions"
  "${PIP[@]}" install --no-build-isolation --index-url https://pypi.org/simple \
    -c "$RECIPE/constraints.txt" -r "$RECIPE/requirements.txt" "${FORKS[@]}"
}
stage dependencies install_base
build_extensions() {
  FLASH_ATTENTION_FORCE_BUILD=TRUE "${PIP[@]}" install --no-build-isolation --no-cache-dir \
    -c "$RECIPE/constraints.txt" flash-attn==2.6.3
  local url
  url=$("$PYTHON" -I "$RECIPE/manage.py" urls pytorch3d)
  FORCE_CUDA=1 "${PIP[@]}" install --no-build-isolation -c "$RECIPE/constraints.txt" "$url"
  url=$("$PYTHON" -I "$RECIPE/manage.py" urls nvidia-curobo)
  "${PIP[@]}" install --no-build-isolation -c "$RECIPE/constraints.txt" "$url"
}
stage extensions build_extensions
stage simulator_patches "$PYTHON" -I "$RECIPE/manage.py" patch --prefix "$ENV_PREFIX" --work-dir "$WORK_DIR"
checkout_simulator() {
  "$PYTHON" -I "$RECIPE/manage.py" checkout --work-dir "$WORK_DIR"
}
stage simulator_source checkout_simulator
# Always rerun package checks and regenerate the activation instructions on resume.
"${PIP[@]}" check
"${PIP[@]}" freeze --all > "$WORK_DIR/pip-freeze.txt"
"$CONDA_COMMAND" list --prefix "$ENV_PREFIX" --explicit > "$WORK_DIR/conda-explicit.txt"
"$PYTHON" -I "$RECIPE/manage.py" activation --prefix "$ENV_PREFIX" --work-dir "$WORK_DIR" --package-root "$PACKAGE_ROOT" --conda-exe "$CONDA_COMMAND" --gpu-model "$GPU_MODEL"
CHECK_ARGS=(--expected-gpus "$EXPECTED_GPUS" --gpu-model "$GPU_MODEL" --output "$WORK_DIR/verification-$(date -u +%Y%m%dT%H%M%SZ)-$$.json")
if ((SKIP_RUNTIME)); then CHECK_ARGS+=(--skip-runtime-checks); fi
"$PYTHON" -I "$RECIPE/verify_environment.py" "${CHECK_ARGS[@]}"
echo "Installed from scratch: $ENV_PREFIX"
echo "Activate in your shell: source '$WORK_DIR/activate.sh'"
echo "Simulator checkout: $WORK_DIR/RoboTwin (assets must still be downloaded)"
echo "Logs and reproducibility records: $WORK_DIR"
if ((SKIP_RUNTIME)); then
  echo "STATUS: PACKAGES INSTALLED; CUDA/NCCL/SAPIEN VERIFICATION PENDING."
else
  echo "STATUS: ENVIRONMENT SMOKE PASSED; real model/data/task smoke still required."
fi
