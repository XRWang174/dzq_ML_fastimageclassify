#!/usr/bin/env bash
# Verify the actual experiment input, then export a review figure without changing the PPT.
set -euo pipefail
export PYTHONIOENCODING=utf-8
script_dir="${BASH_SOURCE[0]%/*}"
if [[ "$script_dir" == "${BASH_SOURCE[0]}" ]]; then script_dir=.; fi
cd -- "$script_dir"
"${PYTHON_BIN:-python}" '../图片/无人机作图/review_paired_inputs.py'
