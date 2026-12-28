#!/usr/bin/env bash
#$ -cwd
#$ -l gpus=1
#$ -l gpu_memory=80G
#$ -l h_rt=06:00:00
#$ -pe omp 8
#$ -j y
set -eo pipefail
SOURCE_NODE="${SOURCE_NODE:-scc-212}"
WORK="/scratch/$USER/finedge"
SOURCE="/net/$SOURCE_NODE/scratch/$USER/finedge"
if [[ "$(hostname -s)" == "$SOURCE_NODE" ]]; then SOURCE="$WORK"; fi
REPO="$WORK/FinEdge"
OLD="$SOURCE/FinEdge"
export FINEDGE_VENV="$WORK/venv"
export HF_HOME="$WORK/hf_cache"
export HF_HUB_CACHE="$HF_HOME/hub"
export HUGGINGFACE_HUB_CACHE="$HF_HUB_CACHE"
export TRANSFORMERS_CACHE="$HF_HUB_CACHE"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export PIP_CACHE_DIR="$WORK/pip_cache"
export TMPDIR="$WORK/tmp"
export OMP_NUM_THREADS=8
export TOKENIZERS_PARALLELISM=false
mkdir -p "$WORK" "$TMPDIR" "$HF_HUB_CACHE" "$PIP_CACHE_DIR"
echo "FinEdge job $JOB_ID on $(hostname -s); source $SOURCE"
nvidia-smi
df -h /scratch
module load miniconda
module load academic-ml/fall-2026
conda activate fall-2026-pyt
if [[ ! -d "$REPO/.git" ]]; then
  git clone https://github.com/pchintar/FinEdge.git "$REPO"
else
  git -C "$REPO" pull --ff-only
fi
cd "$REPO"
git rev-parse --short HEAD
if [[ "$SOURCE" != "$WORK" ]]; then
  # Copy original training subsets and adapter, not the optimizer history.
  for f in data/train.jsonl data/validation.jsonl data/selected/tshirt.jsonl data/extension.jsonl; do
    if [[ ! -s "$f" ]]; then
      mkdir -p "$(dirname "$f")"
      rsync -a "$OLD/$f" "$f"
    fi
  done
  if [[ ! -s runs/extended_eva/adapter/adapter_model.safetensors ]]; then
    mkdir -p runs/extended_eva/adapter
    rsync -a "$OLD/runs/extended_eva/adapter/" runs/extended_eva/adapter/
  fi
  if [[ -d "$SOURCE/hf_cache/hub/models--Qwen--Qwen3.5-9B" ]]; then
    rsync -a --exclude='*.incomplete' "$SOURCE/hf_cache/hub/models--Qwen--Qwen3.5-9B" "$HF_HUB_CACHE/" || echo "Cache copy failed; Hugging Face may download missing files."
  fi
fi
for f in data/train.jsonl data/validation.jsonl data/selected/tshirt.jsonl data/extension.jsonl runs/extended_eva/adapter/adapter_model.safetensors; do
  [[ -s "$f" ]] || { echo "Missing required input: $f" >&2; exit 1; }
done
if [[ ! -f "$FINEDGE_VENV/bin/activate" ]] || ! "$FINEDGE_VENV/bin/python" -c 'import torch, transformers, peft, datasets; assert torch.cuda.is_available()' ; then
  bash setup_scc.sh
fi
source "$FINEDGE_VENV/bin/activate"
python -m pip freeze > "$WORK/final_environment.txt"
python -u prepare_remaining.py
OUT=runs/remaining_eva
if [[ -s "$OUT/metrics.json" && -s "$OUT/adapter/adapter_model.safetensors" ]]; then
  echo "Completed final run already exists; not retraining."
else
  CKPT=$(python - <<'PY'
from pathlib import Path
p=Path("runs/remaining_eva")
valid=[q for q in p.glob("checkpoint-*") if q.is_dir() and
       q.name.split("-")[-1].isdigit() and
       all((q/f).is_file() for f in ("trainer_state.json","optimizer.pt","scheduler.pt","adapter_model.safetensors"))]
print(max(valid,key=lambda q:int(q.name.split("-")[-1])) if valid else "")
PY
)
  if [[ -n "$CKPT" ]]; then
    START=(--resume "$CKPT")
  else
    START=(--start-adapter runs/extended_eva/adapter)
    if [[ -d "$OUT" && -n "$(ls -A "$OUT")" ]]; then
      echo "No complete checkpoint found in $OUT; preserving incomplete results." >&2
      mv "$OUT" "$OUT.incomplete-$(date +%Y%m%d-%H%M%S)"
    fi
  fi
  python -u train.py "${START[@]}" --data data/remaining.jsonl --out "$OUT" \
      --batch 8 --grad-accum 2 --lr 5e-5 --save-steps 250 --eval-steps 250
fi
echo "Final adapter: $(hostname -s):$REPO/$OUT/adapter"
if [[ "$SOURCE" != "$WORK" ]]; then
  # Keep a second scratch copy where the earlier adapters reside, when available.
  mkdir -p "$OLD/$OUT" && rsync -a "$OUT/adapter" "$OUT/metrics.json" "$OLD/$OUT/" || echo "Second scratch copy failed; recover from this job node."
fi
echo "DONE: training and best-validation-loss checkpoint saved. Scratch is not persistent."
