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
# NVIDIA driver older than 580 (e.g. 550 / CUDA 12.4): SUPERMIMIC_CUDA=cu12 is picked automatically. It installs CUDA 12 builds
#   (torch 2.10.0 with its CUDA 12.8 runtime as pip wheels, warp-lang 1.19.0+cu12 from wheels/). The CUDA runtime
#   lives only inside the .venv folders; the system CUDA and the driver are never touched. SUPERMIMIC_CUDA=cu13 forces the default.
# Kimodo (text -> motion, tab "0 동작 생성") gets its own kimodo/.venv. Skip it with SKIP_KIMODO=1.
#   Its post-processing C++ module is vendored as wheels/motion_correction-*.whl (built for glibc >= 2.27),
#   so no compiler, CMake or GitLab download is needed here.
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

# A PYTHONPATH from ROS / conda / another project leaks old packages (e.g. packaging < 24.2) into the
# isolated build environments and the venvs ("setuptools >= 77.0.0 requires packaging >= 24.2"). Ignore it here.
if [ -n "${PYTHONPATH:-}" ] || [ -n "${PYTHONHOME:-}" ]; then
  echo "Ignoring PYTHONPATH=${PYTHONPATH:-} PYTHONHOME=${PYTHONHOME:-} for this setup (it leaks other Python packages into the build)."
  unset PYTHONPATH PYTHONHOME
fi
unset PIP_NO_BUILD_ISOLATION UV_NO_BUILD_ISOLATION
BUILD_CONS="$ROOT/scripts/build-constraints.txt"
# wheels/extra: small pure-Python wheels that some package indexes / company mirrors do not carry (e.g. tqdm 4.67.3,
# which soma-retargeter pins exactly). Offered to uv next to the index with --find-links; same files as upstream PyPI.
EXTRA_WHEELS="$ROOT/wheels/extra"

say "GPU / driver"
if command -v nvidia-smi >/dev/null; then
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
  drv="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | cut -d. -f1)"
  if [ "${drv:-0}" -lt 580 ] && [ -z "${SUPERMIMIC_CUDA:-}" ]; then
    echo "Driver $drv is older than 580, which the default PyTorch 2.15 and warp-lang (CUDA 13 builds) need."
    echo "Using CUDA 12 builds inside the venv instead (SUPERMIMIC_CUDA=cu12): torch 2.10.0 (CUDA 12.8) + warp-lang 1.19.0+cu12."
    echo "System CUDA and driver are not changed."
    SUPERMIMIC_CUDA=cu12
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
# CUDA 13 build (driver >= 580) by default; the CUDA 12 build (driver >= 525) with SUPERMIMIC_CUDA=cu12.
for w in warp_lang-1.19.0-py3-none-manylinux_2_28_x86_64.whl warp_lang-1.19.0+cu12-py3-none-manylinux_2_28_x86_64.whl; do
  if [ ! -f "wheels/$w" ] || ! (cd wheels && grep -F "  $w" SHA256SUMS | sha256sum -c --quiet); then
    cat "wheels/$w".part* > "wheels/$w.tmp" && mv "wheels/$w.tmp" "wheels/$w"
  fi
done
(cd wheels && sha256sum -c SHA256SUMS) || die "wheels/ is incomplete. Run: git pull  (and check the .part files)"
if [ "${SUPERMIMIC_CUDA:-cu13}" = "cu12" ]; then
  WARP="$ROOT/wheels/warp_lang-1.19.0+cu12-py3-none-manylinux_2_28_x86_64.whl"
else
  WARP="$ROOT/wheels/warp_lang-1.19.0-py3-none-manylinux_2_28_x86_64.whl"
fi
echo "warp-lang: $(basename "$WARP")"

say "Package index check"
# Settings that change which versions uv may pick (a company uv.toml or env can hide versions the lockfiles pin).
env | grep -E '^(UV_(INDEX|DEFAULT_INDEX|INDEX_URL|EXTRA_INDEX_URL|EXCLUDE_NEWER|INDEX_STRATEGY|FIND_LINKS)|PIP_INDEX_URL|PIP_EXTRA_INDEX_URL)=' || true
for f in "${XDG_CONFIG_HOME:-$HOME/.config}/uv/uv.toml" /etc/uv/uv.toml; do [ -f "$f" ] && { echo "uv config: $f"; sed 's/^/  /' "$f"; }; done
url="${MIRROR:-https://pypi.org/simple/}"
curl -sSfI --max-time 20 "$url" >/dev/null || curl -sSf --max-time 20 -o /dev/null "$url" || { tls_help "$url"; exit 1; }
echo "ok  $url"
INDEX_ARGS=()
[ -n "$MIRROR" ] && INDEX_ARGS+=(--index-url "$MIRROR")
# A company mirror often lags behind PyPI. Any pinned version that the index (and wheels/extra) does not have is
# relaxed to the newest older version it does have; see scripts/relax_pins.py. The list is printed.
relax() {  # relax <constraints> <overrides> <python> [packages that must stay exact...]
  local c="$1" o="$2" py="$3"; shift 3
  python3 "$ROOT/scripts/relax_pins.py" --cons "$c" --overrides "$o" --python "$py" --uv "$(command -v uv)" --keep "$@" \
    -- --find-links "$EXTRA_WHEELS" "${INDEX_ARGS[@]}"
}

# make_env <project dir> <python version> <editable paths...>
# Exact versions from the project's uv.lock (as constraints), warp-lang from the local wheel.
# SUPERMIMIC_CUDA=cu12: torch is overridden to 2.10.0, the last PyPI release built for CUDA 12 (12.8, runs on driver >= 525);
# its CUDA libraries (nvidia-*-cu12 wheels) install into this .venv only. mjlab declares torch >= 2.14, so this is
# an override; SuperMimic G1 training and play were checked with it.
make_env() {
  local dir="$1" py="$2"; shift 2
  local cons ov edit=() extra=()
  for p in "$@"; do edit+=(-e "$p"); done
  cons="$(mktemp)"; ov="$(mktemp)"
  (cd "$dir" && uv export --frozen --no-hashes --no-dev --no-emit-project --no-header) \
    | grep -vE '^(-e |warp-lang)' > "$cons"
  if [ "${SUPERMIMIC_CUDA:-cu13}" = "cu12" ] && grep -q '^torch==' "$cons"; then
    grep -vE '^(torch==|triton==|nvidia-|cuda-)' "$cons" > "$cons.2" && mv "$cons.2" "$cons"
    echo "torch==2.10.0" > "$ov"
  fi
  relax "$cons" "$ov" "$py" torch || die "Some pinned packages are not available from the package index (see above)."
  [ -s "$ov" ] && extra=(--override "$ov")
  local flavor="${SUPERMIMIC_CUDA:-cu13}"
  if [ -d "$dir/.venv" ] && [ "$(cat "$dir/.venv/.cuda_flavor" 2>/dev/null)" != "$flavor" ]; then
    echo "Rebuilding $dir/.venv for $flavor"; rm -rf "$dir/.venv"
  fi
  (cd "$dir" && uv venv --allow-existing -p "$py" .venv && echo "$flavor" > .venv/.cuda_flavor \
    && VIRTUAL_ENV="$PWD/.venv" uv pip install --no-sources -c "$cons" -b "$BUILD_CONS" --find-links "$EXTRA_WHEELS" "${extra[@]}" "${INDEX_ARGS[@]}" \
         "$WARP" "${edit[@]}")
  rm -f "$cons" "$ov"
}

say "SOMA Retargeter environment (Python 3.12, Newton/Warp)"
make_env soma-retargeter 3.12 .

say "SuperMimic + mjlab environment (Python 3.13, PyTorch, MuJoCo-Warp)"
make_env supermimic 3.13 ../mjlab_research .
# h5py: reads the HOLD dataset's G1 trajectories (.h5) for "HOLD -> 학습 데이터" in the GUI.
# imageio-ffmpeg: a static ffmpeg inside the venv for preview videos, so no system ffmpeg is needed (wheel in wheels/extra).
(cd supermimic && VIRTUAL_ENV="$PWD/.venv" uv pip install --no-sources "${INDEX_ARGS[@]}" --find-links "$EXTRA_WHEELS" "h5py>=3.10" "imageio-ffmpeg>=0.5")

if [ "${SKIP_KIMODO:-0}" != "1" ]; then
  say "Kimodo environment (Python 3.12, PyTorch; NVIDIA text-to-motion)"
  # No upstream uv.lock: versions are pinned by scripts/kimodo-constraints.txt (a freeze of a tested env).
  # torch: 2.10.0 (CUDA 12.8 wheels) in cu12 mode, otherwise the newest PyPI build. CUDA libs stay inside kimodo/.venv.
  KTORCH="torch"; [ "${SUPERMIMIC_CUDA:-cu13}" = "cu12" ] && KTORCH="torch==2.10.0"
  kflavor="${SUPERMIMIC_CUDA:-cu13}"
  if [ -d kimodo/.venv ] && [ "$(cat kimodo/.venv/.cuda_flavor 2>/dev/null)" != "$kflavor" ]; then
    echo "Rebuilding kimodo/.venv for $kflavor"; rm -rf kimodo/.venv
  fi
  kcons="$(mktemp)"; kov="$(mktemp)"; cp scripts/kimodo-constraints.txt "$kcons"
  relax "$kcons" "$kov" 3.12 || die "Some pinned Kimodo packages are not available from the package index (see above)."
  kextra=(); [ -s "$kov" ] && kextra=(--override "$kov")
  (cd kimodo && uv venv --allow-existing -p 3.12 .venv && echo "$kflavor" > .venv/.cuda_flavor \
    && SKIP_MOTION_CORRECTION_IN_SETUP=1 VIRTUAL_ENV="$PWD/.venv" uv pip install --no-sources \
         -c "$kcons" "${kextra[@]}" -b "$BUILD_CONS" --find-links "$EXTRA_WHEELS" "${INDEX_ARGS[@]}" \
         "$KTORCH" -e . "$ROOT/wheels/motion_correction-1.0.0-cp312-cp312-linux_x86_64.whl")
  rm -f "$kcons" "$kov"
fi

say "Folders"
mkdir -p Data/human_soma_data/kimodo Data/robot_data runs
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
import warp as wp
wp.init()
print("warp", wp.__version__, "| CUDA devices:", [str(d) for d in wp.get_cuda_devices()] or "none")
PY
soma-retargeter/.venv/bin/python -c "import newton, warp; print('newton', newton.__version__, '| warp', warp.__version__)"
if [ -x kimodo/.venv/bin/python ]; then
  kimodo/.venv/bin/python -W ignore - <<'PY'
import torch, kimodo, motion_correction._motion_correction  # noqa: F401
from huggingface_hub import get_token
print("kimodo ok | torch", torch.__version__, "| CUDA available:", torch.cuda.is_available(),
      "| Hugging Face token:", "found" if get_token() else "missing (save it in the GUI, tab 0)")
PY
fi
python3 supermimic_gui/supermimic_gui.py --selftest

say "Done. Start the GUI with:  bash scripts/run_gui.sh"
