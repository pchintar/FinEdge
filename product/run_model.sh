#!/usr/bin/env bash
set -euo pipefail
SERVER="${FINEDGE_SERVER:-$HOME/llama-dory2/build/bin/llama-server}"
MODEL="${FINEDGE_GGUF:-$HOME/Downloads/FinEdge/q4-protected.gguf}"
[[ -x "$SERVER" ]] || { echo "Build the pinned runtime: bash deployment/build_llama.sh \"$HOME/llama-dory2\" cpu"; exit 1; }
[[ -s "$MODEL" ]] || { echo "Missing model: $MODEL"; exit 1; }
export CUDA_VISIBLE_DEVICES=""
exec "$SERVER" -m "$MODEL" -ngl 0 -t "${FINEDGE_THREADS:-8}" -c "${FINEDGE_CONTEXT:-4096}" -np 1 \
    --host 127.0.0.1 --port 8080 --cache-ram 0 --no-repack --no-context-shift \
    --override-kv dory2.num_loops=int:2
