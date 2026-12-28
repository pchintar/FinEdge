#!/bin/bash -l
#$ -cwd
#$ -N finedge_dory
#$ -l gpus=1
#$ -l gpu_memory=80G
#$ -l gpu_c=8.0
#$ -l h_rt=24:00:00
#$ -pe omp 8
#$ -j y
set -eo pipefail
HOME_REPO="$HOME/FinEdge"
WORK="/scratch/$USER/finedge"
SOURCE_NODE="${SOURCE_NODE:-scc-212}"
SOURCE="/net/$SOURCE_NODE/scratch/$USER/finedge/FinEdge"
RESULTS="/net/$SOURCE_NODE/scratch/$USER/finedge/dory-runs"
if [[ "$(hostname -s)" == "$SOURCE_NODE" ]]; then
    SOURCE="$WORK/FinEdge"
    RESULTS="$WORK/dory-runs"
fi
REPO="$WORK/dory-code"
if [[ "${FINEDGE_DORY_BENCH:-0}" == "1" ]]; then REPO="$WORK/dory-bench-${JOB_ID:-manual}"; fi
VENV="$WORK/dory-venv"
OUT="$RESULTS/dory_full"
MODEL="nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16"
export FINEDGE_DORY_LOOPS=2
export FINEDGE_DORY_CHECKPOINT_GROUP="${FINEDGE_DORY_CHECKPOINT_GROUP:-4}"
export FINEDGE_DORY_ANSWER_ONLY="${FINEDGE_DORY_ANSWER_ONLY:-0}"
MICRO="${FINEDGE_DORY_BATCH:-2}"
case "$MICRO" in 2|4|8|16) ;; *) echo "Unsupported Dory microbatch $MICRO"; exit 1;; esac
ACCUM=$((16/MICRO))
export HF_HOME="$WORK/hf_cache"
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export PIP_CACHE_DIR="$WORK/pip_cache"
export XDG_CACHE_HOME="$WORK/xdg-cache"
export TORCH_HOME="$WORK/torch-cache"
export PYTHONFAULTHANDLER=1
export TMPDIR="$WORK/tmp"
export TRITON_CACHE_DIR="$WORK/dory-triton"
# Reuse upstream FLA kernel configurations where available before autotuning.
export FLA_CACHE_MODE=full
export OMP_NUM_THREADS=8
export TOKENIZERS_PARALLELISM=false
mkdir -p "$WORK" "$TMPDIR" "$HF_HUB_CACHE" "$PIP_CACHE_DIR" "$REPO" "$RESULTS" "$RESULTS/logs" "$TRITON_CACHE_DIR" "$XDG_CACHE_HOME" "$TORCH_HOME"
echo "Dory2 job ${JOB_ID:-manual} on $(hostname -s); output $OUT"
nvidia-smi
df -h /scratch "$RESULTS"
FREE_KB=$(df -Pk "$RESULTS" | awk 'END {print $4}')
[[ "$FREE_KB" -ge 3145728 ]] || { echo "Insufficient checkpoint storage (<3 GiB free)" >&2; exit 1; }
if ! type module >/dev/null 2>&1; then
    source /etc/profile
fi
type module >/dev/null 2>&1 || { echo "SCC module initialization failed" >&2; exit 127; }
# SCC's miniconda module sources mamba.sh, whose optional function exports
# can return nonzero in a noninteractive shell. Verify the actual environment
# instead of letting errexit terminate the job on these initialization warnings.
set +e
echo "Loading SCC miniconda module..."
module load miniconda
echo "Loading SCC academic-ml module..."
module load academic-ml/fall-2026
if [[ "$(type -t conda)" != function ]]; then
    CONDA_BASE=$(conda info --base)
    if [[ -n "$CONDA_BASE" && -r "$CONDA_BASE/etc/profile.d/conda.sh" ]]; then
        source "$CONDA_BASE/etc/profile.d/conda.sh"
    fi
fi
echo "Activating fall-2026-pyt..."
conda activate fall-2026-pyt
set -e
module is-loaded miniconda || { echo "miniconda module not loaded" >&2; exit 1; }
module is-loaded academic-ml/fall-2026 || { echo "academic-ml module not loaded" >&2; exit 1; }
[[ "${CONDA_DEFAULT_ENV:-}" == "fall-2026-pyt" || "${CONDA_PREFIX:-}" == */fall-2026-pyt ]] || { echo "Conda activation failed" >&2; exit 1; }
python -c 'import sys, torch; print("SCC Python",sys.executable,"PyTorch",torch.__version__); assert torch.cuda.is_available()'
git -C "$HOME_REPO" archive HEAD | tar -x -C "$REPO"
echo "FinEdge revision: $(git -C "$HOME_REPO" rev-parse HEAD)"
cd "$REPO"
mkdir -p data
for f in train.jsonl validation.jsonl manifest.json test256_fresh.jsonl; do
    if [[ ! -s "data/$f" && -s "$SOURCE/data/$f" ]]; then
        rsync -a "$SOURCE/data/$f" "data/$f"
    fi
done
if [[ ! -f "$VENV/bin/activate" ]]; then
    python -m venv --system-site-packages "$VENV"
fi
source "$VENV/bin/activate"
# Reuse the exact NVIDIA revision that passed the SCC training and speed tests.
SHA=0a520e6778e499d80f2170d2300cdcf307e19942
printf '%s\n' "$SHA" > "$RESULTS/dory_automodel_revision.txt"
if [[ ! -f "$VENV/.automodel-$SHA" ]]; then
    python -m pip install "nemo-automodel[fla] @ git+https://github.com/NVIDIA-NeMo/Automodel.git@$SHA" peft datasets accelerate bert-score
    python -m pip check || echo "Review package conflict warnings; import and GPU preflight follow."
    touch "$VENV/.automodel-$SHA"
fi
python - <<'PY'
import torch, transformers, peft, datasets, fla
from nemo_automodel import NeMoAutoModelForCausalLM
from nemo_automodel.components.models.dory2 import Dory2ForCausalLM
assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
assert torch.cuda.device_count()==1, "Expected exactly one scheduler-assigned GPU"
print("Environment:", torch.__version__, transformers.__version__, peft.__version__)
PY
python -m pip freeze > "$RESULTS/dory_environment_${JOB_ID:-manual}.txt"
if [[ "${FINEDGE_DORY_COMPARE_LOOPS:-0}" != "1" ]]; then
    python -u -c 'from dory_backend import probe_gdp; probe_gdp()'
fi
if [[ ! -s data/train.jsonl || ! -s data/validation.jsonl || ! -s data/manifest.json ]]; then
    python -u prepare.py --revision bbd0e0fc02185b3e8cfd6fba6df04129a4fb3e17
fi
python - <<'PY'
import json
from pathlib import Path
m=json.loads(Path("data/manifest.json").read_text())
for f,n in (("train",169959),("validation",1006)):
    count=sum(1 for line in Path("data",f+".jsonl").open() if line.strip())
    assert count==m[f]==n,(f,count,m[f],n)
print("Cleaned training and validation splits verified.")
PY
if [[ "${FINEDGE_DORY_COMPARE_LOOPS:-0}" == "1" ]]; then
    # Evaluation only: leave the trained adapter, checkpoint history and test results untouched.
    [[ -s "$OUT/adapter/adapter_model.safetensors" ]] || { echo "Trained Dory adapter missing" >&2; exit 1; }
    [[ -s "$RESULTS/dory_val128/results.json" && -s "$RESULTS/dory_val128/ours.jsonl" ]] || { echo "Existing two-loop validation results missing" >&2; exit 1; }
    export FINEDGE_DORY_LOOPS=4
    python -u evaluate.py --model "$MODEL" --adapter "$OUT/adapter" --data data/validation.jsonl \
        --limit 128 --batch 1 --no-baseline --out "$RESULTS/dory_val128_loops4"
    python - "$RESULTS" <<'PY'
import json,sys
from pathlib import Path
from common import read_rows,write_json
from evaluate import bootstrap
root=Path(sys.argv[1])
folders=[root/"dory_val128",root/"dory_val128_loops4"]
old,new=[read_rows(p/"ours.jsonl") for p in folders]
assert len(old)==len(new)==128
assert [(r["id"],r["reference"]) for r in old]==[(r["id"],r["reference"]) for r in new], "Validation sample mismatch"
m2,m4=[json.loads((p/"results.json").read_text())["metrics"]["ours"] for p in folders]
comparison=dict(n=128,loops2=m2,loops4=m4,paired_bertscore_4_minus_2=bootstrap(
    [r["bertscore_f1"] for r in new],[r["bertscore_f1"] for r in old]),
    bits_per_byte_delta=m4["bits_per_byte"]-m2["bits_per_byte"],
    evaluation_time_ratio=m4["eval_seconds"]/m2["eval_seconds"])
write_json(root/"dory_loop_comparison.json",comparison)
print("DORY LOOP COMPARISON:",json.dumps(comparison,indent=2),flush=True)
PY
    exit 0
fi
if [[ "${FINEDGE_DORY_BENCH:-0}" == "1" ]]; then
    python -u bench_dory.py --out "$RESULTS/dory_speed_${JOB_ID:-manual}.json"
    exit 0
fi
if [[ -s "$OUT/metrics.json" && -s "$OUT/adapter/adapter_model.safetensors" ]]; then
    echo "Full Dory run already completed."
else
    CKPT=$(python - "$OUT" <<'PY'
import sys,json,zipfile
from pathlib import Path
from safetensors import safe_open
p=Path(sys.argv[1])
def complete(q):
    if not q.is_dir() or not q.name.split("-")[-1].isdigit(): return False
    try:
        if any((q/f).stat().st_size<=0 for f in ("trainer_state.json","optimizer.pt","scheduler.pt","adapter_model.safetensors","rng_state.pth")): return False
        if json.loads((q/"trainer_state.json").read_text())["global_step"]!=int(q.name.split("-")[-1]): return False
        if not all(zipfile.is_zipfile(q/f) for f in ("optimizer.pt","scheduler.pt","rng_state.pth")): return False
        with safe_open(q/"adapter_model.safetensors",framework="pt",device="cpu") as weights:
            if not list(weights.keys()): return False
        return True
    except Exception as exc:
        print(f"Ignoring incomplete checkpoint {q}: {exc}",file=sys.stderr)
        return False
valid=[q for q in p.glob("checkpoint-*") if complete(q)]
print(max(valid,key=lambda q:int(q.name.split("-")[-1])) if valid else "")
PY
)
    START=()
    if [[ -n "$CKPT" ]]; then
        START=(--resume "$CKPT")
    elif [[ -d "$OUT" && -n "$(ls -A "$OUT")" ]]; then
        mv "$OUT" "$OUT.incomplete-$(date +%Y%m%d-%H%M%S)"
    fi
    python -u train.py --model "$MODEL" --data data/train.jsonl --validation data/validation.jsonl \
        --out "$OUT" --init vanilla --rank 16 --batch "$MICRO" --grad-accum "$ACCUM" --max-length 2048 \
        --epochs 1 --lr 1e-4 --save-steps 250 --eval-steps 250 "${START[@]}"
fi
echo "Final adapter saved in $OUT/adapter"
# Same validation slice used for Qwen. If available, compare against the
# identical previously evaluated fresh test sample (no test-based selection).
python -u evaluate.py --model "$MODEL" --adapter "$OUT/adapter" --data data/validation.jsonl \
    --limit 128 --batch 1 --no-baseline --out "$RESULTS/dory_val128"
if [[ -s data/test256_fresh.jsonl ]]; then
    python -u evaluate.py --model "$MODEL" --adapter "$OUT/adapter" --data data/test256_fresh.jsonl \
        --batch 1 --no-baseline --out "$RESULTS/dory_test256_fresh"
fi
echo "DONE: Dory training and evaluation; artifacts in scratch at $RESULTS. Back up the adapter and reports externally."
