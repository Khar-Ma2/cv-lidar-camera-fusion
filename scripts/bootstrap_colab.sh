#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

python -c 'import sys; assert (3, 13) <= sys.version_info < (3, 14), "Use a Python 3.13 runtime"'
python -c 'import torch; assert torch.cuda.is_available(), "Select a GPU runtime in Colab"'
# Keep Colab's installed CUDA build; pip does not use the CPU-only uv source configuration.
python -m pip install --editable . pytest
mkdir -p outputs
python -m pip freeze > outputs/colab-packages.txt
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python - <<'PY'
import json
from pathlib import Path

from fusion3d.training.runtime import environment, require_cuda

require_cuda()
report = environment()
Path('outputs/colab-environment.json').write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps(report, indent=2))
PY
