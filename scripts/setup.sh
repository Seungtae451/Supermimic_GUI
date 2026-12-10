#!/usr/bin/env bash
# One-time setup on the GPU machine (Linux + NVIDIA driver; tested target: RTX 4090).
#   git clone --recursive https://github.com/Seungtae451/Supermimic_GUI.git && cd Supermimic_GUI && bash scripts/setup.sh
# Safe to re-run.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="$(pwd)"
# Use the OS certificate store, not uv's bundled one. Fixes "invalid peer certificate" behind lab/company
# proxies that re-sign TLS (their CA is installed system-wide). UV_NATIVE_TLS is the name in older uv versions.
export UV_SYSTEM_CERTS="${UV_SYSTEM_CERTS:-true}" UV_NATIVE_TLS="${UV_NATIVE_TLS:-1}"
say() { printf '\n\033[1;34m==> %s\033[0m\n' "$*"; }

say "GPU / driver"
if command -v nvidia-smi >/dev/null; then
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
else
  echo "WARNING: nvidia-smi not found. Install the NVIDIA driver (>= 545) before training."
fi

say "uv (Python environment manager used by SuperMimic and SOMA Retargeter)"
if ! command -v uv >/dev/null; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi
uv --version

say "git-lfs (SOMA Retargeter keeps robot models and sample motions in Git LFS)"
if ! git lfs version >/dev/null 2>&1; then
  echo "git-lfs is missing. Install it, then re-run:  sudo apt-get install -y git-lfs"
  exit 1
fi
git lfs install --skip-repo >/dev/null

say "Upstream code (git submodules, pinned commits)"
git submodule sync --recursive
git submodule update --init --recursive
git -C soma-retargeter lfs pull

say "TLS check (PyPI and NVIDIA's package index, which serves warp-lang)"
for url in https://pypi.org/simple/ https://pypi.nvidia.com/; do
  if ! curl -sSfI --max-time 15 "$url" >/dev/null; then
    cat <<MSG
Cannot reach $url with a trusted certificate.
 - Check the clock:  date   (a wrong date makes every certificate invalid)
 - Behind a lab/company proxy: install its root CA into the system store, then re-run:
     sudo cp <proxy-ca>.crt /usr/local/share/ca-certificates/ && sudo update-ca-certificates
   or point uv at it:  export SSL_CERT_FILE=/path/to/proxy-ca-bundle.pem
MSG
    exit 1
  fi
done

say "SOMA Retargeter environment (Python 3.12, Newton/Warp)"
(cd soma-retargeter && uv sync)

say "SuperMimic + mjlab environment (Python 3.13, PyTorch, MuJoCo-Warp)"
(cd supermimic && uv sync)

say "Folders"
mkdir -p Data/human_soma_data Data/robot_data runs
mkdir -p urdf/unitree_g1
cp -r soma-retargeter/soma_retargeter/assets/robotics/unitree/g1/desc/. urdf/unitree_g1/
echo "G1 robot description copied to urdf/unitree_g1/ (reference copy; tools read the upstream files)."

say "Checks"
(cd supermimic && uv run python - <<'PY'
import torch
import mjlab.tasks  # noqa: F401
import supermimic.tasks  # noqa: F401
from mjlab.tasks.registry import list_tasks
print("torch", torch.__version__, "| CUDA available:", torch.cuda.is_available(),
      "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no GPU")
print("SuperMimic tasks:", [t for t in list_tasks() if t.startswith("SuperMimic")])
PY
)
(cd soma-retargeter && uv run python -c "import newton, warp; print('newton', newton.__version__, '| warp', warp.__version__)")
python3 supermimic_gui/supermimic_gui.py --selftest

say "Done. Start the GUI with:  bash scripts/run_gui.sh"
