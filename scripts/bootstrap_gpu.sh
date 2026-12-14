#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
command -v uv >/dev/null
command -v nvidia-smi >/dev/null
nvidia-smi
uv sync --project deploy/gpu --locked --python 3.13
uv pip install --python deploy/gpu/.venv/bin/python --no-deps --editable .
export CUBLAS_WORKSPACE_CONFIG=:4096:8
deploy/gpu/.venv/bin/python -c 'from fusion3d.training.runtime import require_cuda, environment; require_cuda(); print(environment())'
