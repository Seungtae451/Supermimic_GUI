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
# Optional, if GitHub release downloads (uv's managed Python builds) are blocked:
#   UV_PYTHON_INSTALL_MIRROR=<mirror of python-build-standalone releases>   (or install python3.12/3.13 yourself)
#
# Without PYPI_MIRROR the pinned lockfiles are used (uv sync: pypi.org, pypi.nvidia.com for warp-lang).
# With PYPI_MIRROR everything comes from the mirror alone (uv pip install --no-sources): the same packages
# resolve there, including warp-lang (also published on pypi.org), but versions are the newest allowed
# by the projects' constraints rather than the exact lockfile pins.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="$(pwd)"
say() { printf '\n\033[1;34m==> %s\033[0m\n' "$*"; }
die() { printf '\n\033[1;31m%s\033[0m\n' "$*"; exit 1; }

# Use the OS certificate store, not uv's bundled one (fixes "invalid peer certificate" behind proxies whose CA
# is installed system-wide). UV_NATIVE_TLS is the same switch in older uv versions.
export UV_SYSTEM_CERTS="${UV_SYSTEM_CERTS:-true}" UV_NATIVE_TLS="${UV_NATIVE_TLS:-1}"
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

say "git-lfs (SOMA Retargeter keeps robot models and sample motions in Git LFS)"
git lfs version >/dev/null 2>&1 || die "git-lfs is missing. Install it, then re-run:  sudo apt-get install -y git-lfs"
git lfs install --skip-repo >/dev/null

say "Upstream code (git submodules, pinned commits)"
git submodule sync --recursive
git submodule update --init --recursive
git -C soma-retargeter lfs pull

say "Package index check"
if [ -n "$MIRROR" ]; then
  urls=("${MIRROR%/}/")
else
  urls=(https://pypi.org/simple/ https://pypi.nvidia.com/)
fi
for url in "${urls[@]}"; do
  curl -sSfI --max-time 20 "$url" >/dev/null || curl -sSf --max-time 20 -o /dev/null "$url" || { tls_help "$url"; exit 1; }
  echo "ok  $url"
done

# make_env <project dir> <python version> <pip install args...>
make_env() {
  local dir="$1" py="$2"; shift 2
  if [ -n "$MIRROR" ]; then
    (cd "$dir" && uv venv --allow-existing -p "$py" .venv \
      && VIRTUAL_ENV="$PWD/.venv" uv pip install --no-sources --index-url "$MIRROR" "$@")
  else
    (cd "$dir" && uv sync)
  fi
}

say "SOMA Retargeter environment (Python 3.12, Newton/Warp)"
make_env soma-retargeter 3.12 -e .

say "SuperMimic + mjlab environment (Python 3.13, PyTorch, MuJoCo-Warp)"
make_env supermimic 3.13 -e ../mjlab_research -e .

say "Folders"
mkdir -p Data/human_soma_data Data/robot_data runs
mkdir -p urdf/unitree_g1
cp -r soma-retargeter/soma_retargeter/assets/robotics/unitree/g1/desc/. urdf/unitree_g1/
echo "G1 robot description copied to urdf/unitree_g1/ (reference copy; tools read the upstream files)."

say "Checks"
supermimic/.venv/bin/python - <<'PY'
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
