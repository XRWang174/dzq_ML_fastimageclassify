#!/usr/bin/env bash
# 导出鸟／无人机原始 JPEG、分类输入、50～1000 ms 模糊图及对照图。
set -euo pipefail
export PYTHONIOENCODING=utf-8
script_dir="${BASH_SOURCE[0]%/*}"
if [[ "$script_dir" == "${BASH_SOURCE[0]}" ]]; then script_dir=.; fi
cd -- "$script_dir"
"${PYTHON_BIN:-python}" export_motion_examples.py "$@"
