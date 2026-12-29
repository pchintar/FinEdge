#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
VENV="${FINEDGE_VENV:-$PWD/.venv/finedge-product}"
[[ -f product/frontend/dist/index.html ]] || { echo "Run bash product/setup.sh first"; exit 1; }
exec "$VENV/bin/python" -m uvicorn product.api:app --host 127.0.0.1 --port "${FINEDGE_PORT:-8000}"
