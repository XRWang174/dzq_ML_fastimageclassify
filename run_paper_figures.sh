#!/usr/bin/env bash
# 使用已有 64 轮实验结果生成出版尺寸精修图，并执行 PDF 版面核验。
set -euo pipefail
export PYTHONIOENCODING=utf-8
script_dir="${BASH_SOURCE[0]%/*}"
if [[ "$script_dir" == "${BASH_SOURCE[0]}" ]]; then script_dir=.; fi
cd -- "$script_dir"
"${PYTHON_BIN:-python}" '../图片/无人机作图/prepare_workflow_assets.py' --sample-id 'Dataset/test/images/DT (237).jpg#0' "$@"
"${PYTHON_BIN:-python}" '../图片/无人机作图/plot_nature_figures.py' "$@"
"${PYTHON_BIN:-python}" '../图片/无人机作图/audit_nature_bundle.py'
