#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONUNBUFFERED=1
config="${1:-configs/kitti-development.toml}"
storage="${2:-configs/huggingface.toml}"
for variant in m0 m1; do
    python -m fusion3d.cli train --config "$config" --variant "$variant" --storage-config "$storage"
done
