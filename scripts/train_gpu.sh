#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
config="${1:-configs/default.toml}"
variant="${2:-m0}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONUNBUFFERED=1
exec deploy/gpu/.venv/bin/python -m fusion3d.cli train --config "$config" --variant "$variant" "${@:3}"
