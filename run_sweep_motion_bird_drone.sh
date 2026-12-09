#!/usr/bin/env bash
# 默认固定 epoch 61，评估 test1 的 100、95、...、50 ms 运动总耗时。
# 可追加 --run <实验目录> --epoch 61 --times-ms 100 95 90 85 80 75 70 65 60 55 50
# 50～1000 ms：bash run_sweep_motion_bird_drone.sh --times-ms {50..1000..50} --output-stem motion_time_accuracy_epoch_061_50_1000ms
# 分类别对照：追加 --by-class，并将 --output-stem 设为 motion_time_accuracy_epoch_061_50_1000ms_by_class
set -euo pipefail
export PYTHONIOENCODING=utf-8
script_dir="${BASH_SOURCE[0]%/*}"
if [[ "$script_dir" == "${BASH_SOURCE[0]}" ]]; then script_dir=.; fi
cd -- "$script_dir"
"${PYTHON_BIN:-python}" sweep_motion_bird_drone.py "$@"
