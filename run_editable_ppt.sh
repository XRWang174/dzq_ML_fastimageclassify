#!/usr/bin/env bash
# Rebuild the v17 editable PowerPoint from existing vector sources and CSVs.
set -euo pipefail
script_dir="${BASH_SOURCE[0]%/*}"
if [[ "$script_dir" == "${BASH_SOURCE[0]}" ]]; then script_dir=.; fi
cd -- "$script_dir"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File '../图片/无人机作图/editable_ppt_v17/run_editable_ppt.ps1' "$@"
