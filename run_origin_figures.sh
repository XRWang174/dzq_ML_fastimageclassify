#!/usr/bin/env bash
# Native Origin projects from the frozen latest-PPT geometry and verified CSVs.
set -euo pipefail
script_dir="${BASH_SOURCE[0]%/*}"
if [[ "$script_dir" == "${BASH_SOURCE[0]}" ]]; then script_dir=.; fi
cd -- "$script_dir"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File '../图片/无人机作图/origin_de/run_build_origin.ps1' "$@"
