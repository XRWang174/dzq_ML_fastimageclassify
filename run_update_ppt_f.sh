#!/usr/bin/env bash
# Update only native panel f using saved training matrices and current SVG colors.
set -euo pipefail
script_dir="${BASH_SOURCE[0]%/*}"
if [[ "$script_dir" == "${BASH_SOURCE[0]}" ]]; then script_dir=.; fi
cd -- "$script_dir"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File '../图片/无人机作图/editable_ppt_f_v20/run_update_ppt_f.ps1' "$@"
