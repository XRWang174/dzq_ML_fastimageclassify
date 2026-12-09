#!/usr/bin/env bash
# 默认导出 64 轮实验中 epoch 1、10、61 的两组测试混淆矩阵。
# 可追加 --run <实验目录> --epochs 1 10 61，必要时用 --notebook 指定实验定义。
set -euo pipefail
export PYTHONIOENCODING=utf-8
script_dir="${BASH_SOURCE[0]%/*}"
if [[ "$script_dir" == "${BASH_SOURCE[0]}" ]]; then script_dir=.; fi
cd -- "$script_dir"
"${PYTHON_BIN:-python}" confusion_bird_drone.py "$@"
