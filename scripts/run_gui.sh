#!/usr/bin/env bash
# Start the SuperMimic Trainer GUI on http://127.0.0.1:7870/ (extra args are passed through, e.g. --gpu 0 --port 7871).
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.local/bin:$PATH"
# Use the OS certificate store, not uv's bundled one. Fixes "invalid peer certificate" behind lab/company
# proxies that re-sign TLS (their CA is installed system-wide). UV_NATIVE_TLS is the name in older uv versions.
export UV_SYSTEM_CERTS="${UV_SYSTEM_CERTS:-true}"
uv help 2>/dev/null | grep -q -- --system-certs || export UV_NATIVE_TLS=1  # name in uv < 0.9
# setup.sh already built both environments; never re-sync them from the network while the GUI runs.
export UV_NO_SYNC=1
# ROS / conda PYTHONPATH would leak foreign packages into the SOMA / SuperMimic / Kimodo environments.
[ "${SUPERMIMIC_KEEP_PYTHONPATH:-0}" = "1" ] || unset PYTHONPATH PYTHONHOME
exec python3 supermimic_gui/supermimic_gui.py "$@"
