#!/usr/bin/env bash
set -euo pipefail
# Run from the repository root, on a GPU node.
if ! python -c 'import torch; assert torch.cuda.is_available()' 2>/dev/null; then
  echo "Load the SCC PyTorch module and obtain a GPU before setup." >&2
  exit 1
fi
VENV="${FINADAPT_VENV:-$HOME/.venvs/finedge}"
python -m venv --system-site-packages "$VENV"
source "$VENV/bin/activate"
python -m pip install -r requirements.txt
python -m pip check || echo "Review dependency warnings from the SCC system environment."
python - <<'PY'
import torch, transformers, peft, datasets, accelerate
assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
print("GPU:", torch.cuda.get_device_name())
print("PyTorch:", torch.__version__, "CUDA:", torch.version.cuda)
print("transformers:", transformers.__version__, "PEFT:", peft.__version__)
PY
python -m unittest -v test_cpu.py
