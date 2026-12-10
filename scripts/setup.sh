#!/usr/bin/env bash
# One-time setup on the GPU machine (Linux + NVIDIA driver; tested target: RTX 4090). Safe to re-run.
#
#   git clone --recursive https://github.com/Seungtae451/Supermimic_GUI.git && cd Supermimic_GUI
#   bash scripts/setup.sh
#
# Company / lab network with its own PyPI mirror (Nexus, Artifactory, devpi, ...):
#   PYPI_MIRROR=https://<mirror-host>/.../simple bash scripts/setup.sh
# Optional, if the mirror or a TLS-inspecting proxy uses an internal CA that is not in the system store:
#   SSL_CERT_FILE=/path/to/company-ca-bundle.pem
# Optional, NVIDIA driver older than 580: TORCH_CUDA=cu126 (picked automatically) installs torch 2.14.1+cu126
#   from https://download.pytorch.org/whl/cu126 or PYTORCH_INDEX=<mirror of download.pytorch.org/whl>.
# Optional, if GitHub release downloads (uv's managed Python builds) are blocked:
#   UV_PYTHON_INSTALL_MIRROR=<mirror of python-build-standalone releases>   (or install python3.12/3.13 yourself)
#
# warp-lang (142 MB, normally from pypi.nvidia.com) is vendored in wheels/ as two <100 MB parts and checked
# against SHA256SUMS (same hash as the upstream lockfile). Both environments are built with
# `uv pip install --no-sources`, pinned to the exact versions of each upstream uv.lock (exported as
# constraints), with warp-lang taken from that local wheel. Everything else comes from PyPI or PYPI_MIRROR.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="$(pwd)"
say() { printf '\n\033[1;34m==> %s\033[0m\n' "$*"; }
die() { printf '\n\033[1;31m%s\033[0m\n' "$*"; exit 1; }

# Use the OS certificate store, not uv's bundled one (fixes "invalid peer certificate" behind proxies whose CA
# is installed system-wide). UV_NATIVE_TLS is the same switch in older uv versions.
export UV_SYSTEM_CERTS="${UV_SYSTEM_CERTS:-true}"
MIRROR="${PYPI_MIRROR:-}"
if [ -n "$MIRROR" ]; then
  export UV_DEFAULT_INDEX="$MIRROR" PIP_INDEX_URL="$MIRROR"
  echo "Using PyPI mirror: $MIRROR"
fi
[ -n "${SSL_CERT_FILE:-}" ] && { [ -f "$SSL_CERT_FILE" ] || die "SSL_CERT_FILE=$SSL_CERT_FILE does not exist"; \
  export REQUESTS_CA_BUNDLE="$SSL_CERT_FILE" CURL_CA_BUNDLE="$SSL_CERT_FILE"; }

tls_help() {
  cat <<MSG
Cannot reach $1 with a trusted certificate.
 - Check the clock:  date   (a wrong date makes every certificate invalid)
 - Company network with a package mirror:  PYPI_MIRROR=https://<mirror>/.../simple bash scripts/setup.sh
 - Internal CA: install it system-wide and re-run
     sudo cp <company-ca>.crt /usr/local/share/ca-certificates/ && sudo update-ca-certificates
   or pass it:  SSL_CERT_FILE=/path/to/company-ca-bundle.pem bash scripts/setup.sh
MSG
}

say "GPU / driver"
if command -v nvidia-smi >/dev/null; then
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
  drv="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | cut -d. -f1)"
  if [ "${drv:-0}" -lt 580 ] && [ -z "${TORCH_CUDA:-}" ]; then
    echo "Driver $drv is older than 580, which the default PyTorch 2.15 and warp-lang (CUDA 13 builds) need."
    echo "Using CUDA 12 builds instead: torch 2.14.1+cu126 and warp-lang 1.19.0+cu12 (TORCH_CUDA=cu126)."
    echo "Simplest alternative: update the driver to >= 580, then re-run with TORCH_CUDA=default."
    TORCH_CUDA=cu126
  fi
else
  echo "WARNING: nvidia-smi not found. Install the NVIDIA driver (>= 545) before training."
fi

say "uv (Python environment manager used by SuperMimic and SOMA Retargeter)"
export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null; then
  if [ -n "$MIRROR" ] || ! curl -LsSf --max-time 60 https://astral.sh/uv/install.sh | sh; then
    echo "Installing uv with pip${MIRROR:+ from the mirror}"
    python3 -m pip install --user --upgrade uv || die "Could not install uv. Install it manually: https://docs.astral.sh/uv/"
  fi
fi
uv --version
# uv older than 0.9 calls the system-certificate switch UV_NATIVE_TLS (newer versions warn about that name).
uv help 2>/dev/null | grep -q -- --system-certs || export UV_NATIVE_TLS=1

say "git-lfs (SOMA Retargeter keeps robot models and sample motions in Git LFS)"
git lfs version >/dev/null 2>&1 || die "git-lfs is missing. Install it, then re-run:  sudo apt-get install -y git-lfs"
git lfs install --skip-repo >/dev/null

say "Upstream code (git submodules, pinned commits)"
git submodule sync --recursive
git submodule update --init --recursive
git -C soma-retargeter lfs pull

say "Local warp-lang wheels (wheels/)"
# CUDA 13 build (driver >= 580) by default; the CUDA 12 build (driver >= 525) with TORCH_CUDA=cu126.
for w in warp_lang-1.19.0-py3-none-manylinux_2_28_x86_64.whl warp_lang-1.19.0+cu12-py3-none-manylinux_2_28_x86_64.whl; do
  if [ ! -f "wheels/$w" ] || ! (cd wheels && grep -F "  $w" SHA256SUMS | sha256sum -c --quiet); then
    cat "wheels/$w".part* > "wheels/$w.tmp" && mv "wheels/$w.tmp" "wheels/$w"
  fi
done
(cd wheels && sha256sum -c SHA256SUMS) || die "wheels/ is incomplete. Run: git pull  (and check the .part files)"
if [ "${TORCH_CUDA:-default}" = "cu126" ]; then
  WARP="$ROOT/wheels/warp_lang-1.19.0+cu12-py3-none-manylinux_2_28_x86_64.whl"
else
  WARP="$ROOT/wheels/warp_lang-1.19.0-py3-none-manylinux_2_28_x86_64.whl"
fi
echo "warp-lang: $(basename "$WARP")"

say "Package index check"
url="${MIRROR:-https://pypi.org/simple/}"
curl -sSfI --max-time 20 "$url" >/dev/null || curl -sSf --max-time 20 -o /dev/null "$url" || { tls_help "$url"; exit 1; }
echo "ok  $url"

# make_env <project dir> <python version> <editable paths...>
# Exact versions from the project's uv.lock (as constraints), warp-lang from the local wheel.
make_env() {
  local dir="$1" py="$2"; shift 2
  local cons edit=()
  for p in "$@"; do edit+=(-e "$p"); done
  cons="$(mktemp)"
  (cd "$dir" && uv export --frozen --no-hashes --no-dev --no-emit-project --no-header) \
    | grep -vE '^(-e |warp-lang)' > "$cons"
  (cd "$dir" && uv venv --allow-existing -p "$py" .venv \
    && VIRTUAL_ENV="$PWD/.venv" uv pip install --no-sources -c "$cons" ${MIRROR:+--index-url "$MIRROR"} \
         "$WARP" "${edit[@]}")
  rm -f "$cons"
}

say "SOMA Retargeter environment (Python 3.12, Newton/Warp)"
make_env soma-retargeter 3.12 .

say "SuperMimic + mjlab environment (Python 3.13, PyTorch, MuJoCo-Warp)"
make_env supermimic 3.13 ../mjlab_research .
if [ "${TORCH_CUDA:-default}" = "cu126" ]; then
  # mjlab's own cu126 option (mjlab_research/uv.lock): torch 2.14.1+cu126 from the PyTorch index
  # (or PYTORCH_INDEX, a mirror of https://download.pytorch.org/whl). Its CUDA 12 libraries come from PyPI.
  tidx="${PYTORCH_INDEX:-https://download.pytorch.org/whl}/cu126"
  echo "Installing torch 2.14.1+cu126 from $tidx"
  VIRTUAL_ENV="$ROOT/supermimic/.venv" uv pip install --no-sources --index-strategy unsafe-best-match \
    --index-url "$tidx" --extra-index-url "${MIRROR:-https://pypi.org/simple}" "torch==2.14.1+cu126" \
    || die "Could not download the CUDA 12.6 PyTorch from $tidx. Update the NVIDIA driver to >= 580 instead, or set PYTORCH_INDEX to a mirror."
fi

say "Folders"
mkdir -p Data/human_soma_data Data/robot_data runs
mkdir -p urdf/unitree_g1
cp -r soma-retargeter/soma_retargeter/assets/robotics/unitree/g1/desc/. urdf/unitree_g1/
echo "G1 robot description copied to urdf/unitree_g1/ (reference copy; tools read the upstream files)."

say "Checks"
MUJOCO_GL=disable supermimic/.venv/bin/python - <<'PY'  # install check only; rendering is not needed here
import torch
import mjlab.tasks  # noqa: F401
import supermimic.tasks  # noqa: F401
from mjlab.tasks.registry import list_tasks
print("torch", torch.__version__, "| CUDA available:", torch.cuda.is_available(),
      "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no GPU")
print("SuperMimic tasks:", [t for t in list_tasks() if t.startswith("SuperMimic")])
PY
soma-retargeter/.venv/bin/python -c "import newton, warp; print('newton', newton.__version__, '| warp', warp.__version__)"
python3 supermimic_gui/supermimic_gui.py --selftest

say "Done. Start the GUI with:  bash scripts/run_gui.sh"
