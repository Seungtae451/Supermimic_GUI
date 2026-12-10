#!/usr/bin/env bash
# Start the SuperMimic Trainer GUI on http://127.0.0.1:7870/ (extra args are passed through, e.g. --gpu 0 --port 7871).
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.local/bin:$PATH"
exec python3 supermimic_gui/supermimic_gui.py "$@"
