#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-python3}"
VENV="${FINEDGE_VENV:-$PWD/.venv/finedge-product}"
"$PYTHON" -c 'import sys; assert (3,10)<=sys.version_info[:2]<(3,13), "Use Python 3.10–3.12 (3.11 recommended on Intel Mac)"'
"$PYTHON" -m venv "$VENV"
"$VENV/bin/python" -m pip install -r product/requirements.txt
if [[ "${1:-}" == "--hybrid" ]]; then
    "$VENV/bin/python" -m pip install -r product/requirements-hybrid.txt
    "$VENV/bin/python" - <<'PY'
import os
from pathlib import Path
from sentence_transformers import SentenceTransformer
target=Path(os.environ.get("FINEDGE_DATA_DIR",Path.home()/".finedge"))/"embeddings"
if not target.is_dir():
    target.parent.mkdir(parents=True,exist_ok=True)
    model=SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2",device="cpu")
    model.save(str(target))
print("Local embeddings:",target)
PY
elif [[ $# -ne 0 ]]; then
    echo "Usage: bash product/setup.sh [--hybrid]" >&2; exit 2
fi
(cd product/frontend && if [[ -f package-lock.json ]]; then npm ci; else npm install; fi && npm run build)
echo "Setup complete. Run bash product/run.sh"
