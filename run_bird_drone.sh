#!/usr/bin/env bash
# 在 Git Bash / WSL 中运行；PYTHON_BIN 可指定已装好依赖的 Python。
# bash run_bird_drone.sh --prepare-only  仅下载、划分和展示
# bash run_bird_drone.sh                 完整执行（包含训练）
set -euo pipefail
export PYTHONIOENCODING=utf-8
script_dir="${BASH_SOURCE[0]%/*}"
if [[ "$script_dir" == "${BASH_SOURCE[0]}" ]]; then script_dir=.; fi
cd -- "$script_dir"
case "${1:-}" in
  --prepare-only) export BIRD_DRONE_PREPARE_ONLY=1 ;;
  ""|--full) export BIRD_DRONE_PREPARE_ONLY=0 ;;
  *) echo "Usage: bash run_bird_drone.sh [--prepare-only|--full]" >&2; exit 2 ;;
esac
"${PYTHON_BIN:-python}" - <<'PY'
from pathlib import Path
from datetime import datetime
import nbformat
from nbclient import NotebookClient

root = Path.cwd()
output = root / 'data' / 'bird_drone_v5' / 'notebooks'
output.mkdir(parents=True, exist_ok=True)
target = output / ('bird-drone-' + datetime.now().strftime('%Y%m%d_%H%M%S_%f') + '.ipynb')
notebook = nbformat.read(root / 'bird-drone-classify.ipynb', as_version=4)

class StreamingClient(NotebookClient):
    def process_message(self, msg, cell, cell_index):
        if msg['msg_type'] == 'stream':
            print(msg['content']['text'], end='', flush=True)
        return super().process_message(msg, cell, cell_index)

client = StreamingClient(notebook, timeout=None, kernel_name='python3',
                        resources={'metadata': {'path': str(root)}})
try:
    client.execute()
finally:
    nbformat.write(notebook, target)
    print('Executed notebook:', target)
PY
