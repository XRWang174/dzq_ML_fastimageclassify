#!/usr/bin/env bash
set -euo pipefail
export PYTHONIOENCODING=utf-8
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
"${PYTHON_BIN:-python}" tune_bird_drone.py "$@"
