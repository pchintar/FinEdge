#!/usr/bin/env bash
set -euo pipefail
if [[ $# -lt 1 || $# -gt 2 ]]; then
    echo "Usage: bash deployment/build_llama.sh /path/to/llama-dory2 [cpu|cuda]" >&2
    exit 2
fi
DIR="$1"
MODE="${2:-cpu}"
REV=c7a2009584dce855eb7dece379010e89f1ceb521
case "$MODE" in cpu) CUDA=OFF;; cuda) CUDA=ON;; *) exit 2;; esac
if [[ ! -d "$DIR/.git" ]]; then
    git clone --depth 1 --branch nemotron-academia https://github.com/shan18/llama.cpp.git "$DIR"
fi
if [[ "$(git -C "$DIR" rev-parse HEAD)" != "$REV" ]]; then
    [[ -z "$(git -C "$DIR" status --porcelain --untracked-files=no)" ]] || {
        echo "Refusing to switch a dirty runtime checkout" >&2; exit 1;
    }
    git -C "$DIR" fetch --depth 1 origin "$REV"
    git -C "$DIR" checkout --detach FETCH_HEAD
fi
[[ "$(git -C "$DIR" rev-parse HEAD)" == "$REV" ]]
cmake -S "$DIR" -B "$DIR/build" -DCMAKE_BUILD_TYPE=Release \
    -DGGML_CUDA="$CUDA" -DGGML_METAL=OFF -DGGML_NATIVE=ON \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=ON \
    -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_CURL=OFF
cmake --build "$DIR/build" --target llama-imatrix llama-quantize llama-server --parallel "${BUILD_JOBS:-4}"
