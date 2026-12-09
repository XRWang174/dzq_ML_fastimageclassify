#!/usr/bin/env bash
# Re-evaluate all training targets with saved epoch 1/10/61 weights and update the paper figure.
set -euo pipefail
export PYTHONIOENCODING=utf-8
script_dir="${BASH_SOURCE[0]%/*}"
if [[ "$script_dir" == "${BASH_SOURCE[0]}" ]]; then script_dir=.; fi
cd -- "$script_dir"
"${PYTHON_BIN:-python}" '../图片/无人机作图/prepare_training_confusion.py'
"${PYTHON_BIN:-python}" '../图片/无人机作图/plot_nature_figures.py'
"${PYTHON_BIN:-python}" '../图片/无人机作图/audit_nature_bundle.py'
