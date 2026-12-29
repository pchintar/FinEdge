# FinEdge: recurrence-aware GGUF quantization and inference

This pipeline applies the *trajectory calibration* principle from Li,
[Quantizing Looped Transformers](https://arxiv.org/abs/2609.30820), to
Dory2 using the CPU-native GGUF quantizer. This is **not** full Hessian GPTQ:
llama.cpp's importance matrix stores diagonal activation second moments.
The pinned runtime reuses the same physical weights at every loop; the
pipeline audits observation counts and raw accumulated statistics before
quantizing. It also tests a targeted higher-precision recurrence-control
variant rather than assuming ordinary INT4 preserves financial performance.

No additional training or modification of the original adapter is required.
See the [project README](../README.md) for measured GPU and CPU results.

## SCC: export and calibrate

Use the existing Dory environment (created by `job_dory_scc.sh`), a compute
node, and scratch storage. Do not run calibration or model merging on a
login node. The paths below follow the existing repository's SCC layout;
set SOURCE_NODE to the node holding your completed adapter and prepared data.

```bash
cd ~/FinEdge
git fetch origin
git switch cpu-trajectory-quantization

module load miniconda
module load academic-ml/fall-2026
conda activate fall-2026-pyt
WORK=/scratch/$USER/finedge
SOURCE_NODE=scc-212
SOURCE=/net/$SOURCE_NODE/scratch/$USER/finedge
[[ "$(hostname -s)" == "$SOURCE_NODE" ]] && SOURCE="$WORK"
source "$SOURCE/dory-venv/bin/activate"  # verified existing Dory venv
export HF_HOME="$WORK/hf_cache"
export HF_HUB_CACHE="$HF_HOME/hub"
export TOKENIZERS_PARALLELISM=false
ADAPTER="$SOURCE/dory-runs/dory_full/adapter"
DATA="$SOURCE/FinEdge/data"
OUT="$WORK/cpu-deploy"
LLAMA="$WORK/llama-dory2"
mkdir -p "$OUT"
test -s "$ADAPTER/adapter_model.safetensors"
test -s "$DATA/train.jsonl"
test -s "$DATA/validation.jsonl"
```

If the Dory venv exists on the source node only, use that existing working
environment or recreate the environment exactly as in `job_dory_scc.sh`;
do not blindly upgrade its torch/transformers packages. Confirm the base
checkpoint matches training (prefer the exact cached HF snapshot or pass
`--base /path/to/snapshot`). Have at least ~40 GB of available scratch space
in addition to the software environment and original cached model. Every
output subdirectory is new; choose a new name for reruns.

Build the NVIDIA-recommended pinned runtime. CPU builds require CMake and a
C/C++ compiler; the CUDA option additionally requires a CUDA toolkit and a
scheduler-allocated GPU. Set `BUILD_JOBS` to your allocated CPU count.

```bash
module load cuda/13.2
BUILD_JOBS=8 bash deployment/build_llama.sh "$LLAMA" cuda
# For a CPU-only build instead: bash deployment/build_llama.sh "$LLAMA" cpu
```

The converter also needs the Python dependencies declared by the pinned
llama.cpp checkout. Use the working Dory Python and install only missing
dependencies; do not replace its PyTorch wheel with the converter's pinned
CPU wheel. For the converter, use the same Python environment and the local
`gguf-py` package.

```bash
python -u deployment/quantize_dory.py merge \
  --adapter "$ADAPTER" --local-files-only --out "$OUT/merged"
# On GPU use --device cuda for the merge, if desired.
python -u "$LLAMA/convert_hf_to_gguf.py" "$OUT/merged" \
  --outtype bf16 --outfile "$OUT/FinEdge-BF16.gguf"

EXCLUDE=()
for f in "$DATA/test.jsonl" "$DATA/test256_fresh.jsonl"; do
  [[ ! -s "$f" ]] || EXCLUDE+=("$f")
done
python -u deployment/quantize_dory.py prepare \
  --tokenizer "$OUT/merged" --train "$DATA/train.jsonl" \
  --validation "$DATA/validation.jsonl" --exclude "${EXCLUDE[@]}" \
  --out "$OUT/calibration"

python -u deployment/quantize_dory.py quantize \
  --llama "$LLAMA" --model "$OUT/FinEdge-BF16.gguf" \
  --calibration "$OUT/calibration/calibration.txt" \
  --out "$OUT/quants" --chunks 16 --ctx 512 --threads 8 --gpu-layers 999 --q5
# Use --gpu-layers 0 for CPU-only calibration.
```

The original SCC calibration required a null-input guard in the pinned runtime's `tools/imatrix/imatrix.cpp` callback: before dereferencing `t->src[0]` or `t->src[1]`, return false if either is null. Rebuild `llama-imatrix` after this change if the original revision segfaults at calibration startup. This does not modify model weights or inference kernels.

**Candidates:** ordinary Q4_K_M, one-loop calibrated Q4_K_M, joint
1/2/3/4-loop calibrated Q4_K_M, and joint-calibrated Q4_K_M with the loop
conditioners, adaptive state-update projection and GDP alpha/beta
projection tensors in high precision. Optional Q5_K_M uses the same
protected set as a quality fallback. All directly quantize the *same*
merged BF16 GGUF; there is no GPTQ-to-GGUF requantization. Control tensors
can be unquantized already in a baseline; inspect the reported tensor
types and file sizes, rather than assuming all overrides changed them.

For a faster initial smoke test, use `--chunks 2 --loops 1 2` with a fresh
output directory. For the final comparison, use the default 1–4 sweep
and more chunks if accuracy requires it. The same calibration corpus
and token budget are used at each loop count. The combined matrix
accumulates raw squared activations and counts across budgets, so each
shared projection's invocation contributes once per observed token.
One-loop calibration is a deployment-budget baseline, not the paper's
exact first-invocation GPTQ ablation (Dory conditions on budget as well as
loop progress).

## Paired evaluation (GPU primary; CPU optional)

Run a small validation pilot first, then the identical 128 rows used in
the original FinEdge validation. Keep the loop count, context and decoding
parameters identical across candidates. This server benchmark explicitly
passes token IDs from the original non-thinking chat template and uses greedy decoding.
Use the CUDA build, offload all supported layers and score on GPU. Set
`LLAMA_ARG_CACHE_RAM=0` to disable the server's cross-request prompt cache.

```bash
LLAMA_ARG_CACHE_RAM=0 python -u deployment/bench_gguf.py --llama "$LLAMA" \
  --data "$OUT/calibration/validation.jsonl" --out "$OUT/val32" \
  --models bf16="$OUT/FinEdge-BF16.gguf" \
    plain="$OUT/quants/q4-plain.gguf" single="$OUT/quants/q4-single.gguf" \
    trajectory="$OUT/quants/q4-trajectory.gguf" \
    protected="$OUT/quants/q4-protected.gguf" q5="$OUT/quants/q5-protected.gguf" \
  --loops 2 --limit 32 --threads 8 --gpu-layers 999 --bertscore --score-device cuda
```

For final validation, use `--limit 0 --out "$OUT/val128"` and narrow to
the BF16 reference and promising candidates. Inspect paired BERTScore confidence intervals, numeric overlap, truncated/empty answers, latency, host RSS and model bytes (GPU VRAM is not measured by the benchmark). Q4-Protected was selected on validation; do not tune on test.

Run a native HF-vs-BF16-GGUF parity check on the identical validation IDs
before attributing changes to quantization: compare the original
`evaluate.py` two-loop predictions against the BF16 GGUF JSONL and scores.
Different backends need not be bitwise identical. If the BF16 GGUF
baseline itself loses substantial quality, stop and investigate fidelity
before selecting any quantized checkpoint.

After selection, prepare the untouched test inputs and evaluate only the
chosen checkpoint and BF16 reference:

```bash
python deployment/quantize_dory.py heldout --tokenizer "$OUT/merged" \
  --data "$DATA/test256_fresh.jsonl" --out "$OUT/test256.jsonl"
# Repeat bench_gguf.py with --data "$OUT/test256.jsonl", --limit 0,
# a fresh --out, and --models bf16=... selected=...
```

BERTScore and numeric token overlap are quality proxies, not proof of
financial factual correctness. Compare published reference predictions by ID on the exact same test subset, with identical BERTScore settings and generation limits.

## Optional CPU inference

Copy only the selected GGUF plus relevant reports off SCC before scratch
expires. On your Intel Mac, install CMake and Xcode command-line tools,
then build the pinned runtime natively using `build_llama.sh`. Do not
reuse SCC-built Linux binaries on macOS.

```bash
bash deployment/build_llama.sh "$HOME/llama-dory2" cpu
"$HOME/llama-dory2/build/bin/llama-server" -m /path/to/selected.gguf \
  -ngl 0 -t 8 -c 4096 -np 1 --host 127.0.0.1 --port 8080 \
  --cache-ram 0 --no-repack --override-kv dory2.num_loops=int:2
```

This serves an OpenAI-compatible local API. Choose the loop count and
thread count based on measured quality and hardware latency; one loop is
a separate trade-off, not a free speedup. Model file size excludes KV
cache, GDP state and runtime allocations. A local server needs no paid
API or GPU.

## Lightweight unit tests

```bash
PYTHONPATH="$LLAMA/gguf-py" python -m unittest deployment.test_quantize -v
```

These test adapter-key mapping, GGUF metadata parsing, loop observation
counts, combined statistics, protected tensors and numerical metrics.
Actual checkpoint export, llama.cpp compilation and measured model
quality must be verified on SCC.
