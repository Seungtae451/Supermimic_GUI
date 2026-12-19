#!/usr/bin/env bash
# Rebuild the F26 runtimes the GUI needs, outside /tmp so they survive reboots (DGX Spark / Linux ARM64). Safe to re-run.
#
#   bash supermimic_gui/tools/f26_runtimes_setup.sh            # -> ~/stkim_ws/f26_runtimes
#   F26_RUNTIMES=/other/dir bash supermimic_gui/tools/f26_runtimes_setup.sh
#
# What it builds (pinned):
#   supermimic/      HybridRobotics/supermimic 5fb9229 (the revision HR2 supermimic-v10/README pins) + mjlab_research 379c55e, `uv sync --frozen` (Python 3.13,
#                    torch 2.15 cu132, warp 1.19, mujoco-warp 4.0.1) + h5py, huggingface_hub   -> sm_python
#   soma-retargeter/ NVIDIA/soma-retargeter cbdb2b4 with its Git LFS assets
#   umr/             hanyang9/UMR d1cdaed + HR2 soma-v10/umr-v10/umr-soma-v10.patch            -> umr_checkout
#   umr-py312/       Python 3.12 env for HR2 runtime.sh (V10_UMR_PYTHON_ENV): torch 2.9.1 cu130 + smplx (ZhengyiLuo
#                    fork). Everything else comes from HR2's own .venv, which runtime.sh puts on PYTHONPATH after it.
#   umr-extra/       V10_UMR_EXTRA_PACKAGES: soma_retargeter -> the pinned checkout (with assets), as the old /tmp setup.
# shortcut: the UMR method ("SOMA + UMR") also needs embreex, which has no aarch64 wheel (build Embree 4 + embreex from
#   source into $F26_RUNTIMES/embree when that method is needed). The default "SOMA만" pipeline does not use it.
set -euo pipefail
R="${F26_RUNTIMES:-$HOME/stkim_ws/f26_runtimes}"
HR2="${F26_HR2:-$HOME/Documents/ChatGPT/Humanoid Retargeting 2}"
APP="$(cd "$(dirname "$0")/../.." && pwd)"
unset PYTHONPATH PYTHONHOME
export UV_SYSTEM_CERTS=true PATH="$HOME/.local/bin:$PATH"
command -v uv >/dev/null || { echo "uv is required (https://docs.astral.sh/uv/)"; exit 1; }
git lfs version >/dev/null || { echo "git-lfs is required"; exit 1; }
mkdir -p "$R" && cd "$R"

clone() {  # clone <dir> <url> <commit>
  [ -d "$1/.git" ] || git clone -q "$2" "$1"
  git -C "$1" fetch -q origin "$3" 2>/dev/null || true
  git -C "$1" checkout -q "$3"
}
clone supermimic https://github.com/HybridRobotics/supermimic.git 5fb92297ab4fe3d86629d9f0c635334791bb0d5f
clone mjlab_research https://github.com/HybridRobotics/mjlab_research.git 379c55e88b1dec73f93943e524a879b2ebbf45c5
clone soma-retargeter https://github.com/NVIDIA/soma-retargeter.git cbdb2b494a2af82137bf9b6f15122d60167281c4
git -C soma-retargeter lfs pull
clone umr https://github.com/hanyang9/UMR.git d1cdaedaf67a827198da71c5fa831f48b2e51f91
git -C umr apply --check "$HR2/soma-v10/umr-v10/umr-soma-v10.patch" 2>/dev/null && git -C umr apply "$HR2/soma-v10/umr-v10/umr-soma-v10.patch"

echo "== SuperMimic venv"
(cd supermimic && uv sync --frozen && VIRTUAL_ENV="$PWD/.venv" uv pip install -q h5py huggingface_hub)

echo "== runtime.sh Python 3.12 env"
[ -x umr-py312/bin/python ] || uv venv -q -p python3.12 umr-py312
VIRTUAL_ENV="$PWD/umr-py312" uv pip install -q "torch==2.9.1" --index-url https://download.pytorch.org/whl/cu130
VIRTUAL_ENV="$PWD/umr-py312" uv pip install -q --no-deps "smplx @ git+https://github.com/ZhengyiLuo/smplx.git"
mkdir -p umr-extra embree/lib
ln -sfn "$R/soma-retargeter/soma_retargeter" umr-extra/soma_retargeter

echo "== checks"
supermimic/.venv/bin/python -c "import torch, mjlab, supermimic, warp; print('sm_python ok | torch', torch.__version__, '| CUDA', torch.cuda.is_available())"
(cd "$HR2" && V10_UMR_PYTHON_ENV="$R/umr-py312" V10_UMR_EXTRA_PACKAGES="$R/umr-extra" V10_UMR_EMBREE_LIB="$R/embree/lib" \
  bash soma-v10/umr-v10/runtime.sh -c "import torch, smplx, newton, soma_retargeter; print('runtime.sh ok | torch', torch.__version__, '| CUDA', torch.cuda.is_available(), '|', soma_retargeter.__file__)")

S="$APP/f26_settings.json"
if [ ! -f "$S" ] && [ "$R" = "$HOME/stkim_ws/f26_runtimes" ]; then
  printf '{\n "sm_python": "~/stkim_ws/f26_runtimes/supermimic/.venv/bin/python",\n "umr_checkout": "~/stkim_ws/f26_runtimes/umr"\n}\n' > "$S"
  echo "wrote $S"
elif [ "$R" != "$HOME/stkim_ws/f26_runtimes" ]; then
  echo "Set sm_python, umr_checkout, umr_python_env, umr_extra_packages, umr_embree_lib in $S to the paths under $R"
fi
echo "Done: $R"
