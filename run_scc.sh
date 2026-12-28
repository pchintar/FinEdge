#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source "${FINADAPT_VENV:-$HOME/.venvs/finedge}/bin/activate"
export HF_HOME="${HF_HOME:-/scratch/$USER/finedge-cache}"
export TOKENIZERS_PARALLELISM=false
mkdir -p "$HF_HOME" runs
python -m pip freeze > runs/environment.txt
nvidia-smi
case "${1:-pilot}" in
  pilot)
    if [[ ! -s data/manifest.json ]]; then python -u prepare.py; fi
    if [[ ! -s data/pilot/selection.json ]]; then
      python -u select_data.py --out data/pilot --pool-limit 2048 --budget 512
    fi
    python -u train.py --data data/pilot/tshirt.jsonl --out runs/pilot_eva --calibration 128 --max-steps 20 --gradient-checkpointing
    python -u evaluate.py --adapter runs/pilot_eva/adapter --data data/validation.jsonl --limit 100 --no-baseline --out runs/pilot_eval
    ;;
  full)
    if [[ ! -s data/manifest.json ]]; then python -u prepare.py; fi
    if [[ ! -s data/selected/selection.json ]]; then
      python -u select_data.py --budget 50000
    fi
    python -u train.py --out runs/full_eva --gradient-checkpointing
    python -u evaluate.py --adapter runs/full_eva/adapter --out runs/full_eval
    ;;
  controls)
    python -u train.py --init vanilla --data data/selected/random.jsonl --out runs/random_lora --gradient-checkpointing
    python -u train.py --init vanilla --data data/selected/tshirt.jsonl --out runs/tshirt_lora --gradient-checkpointing
    for r in random_lora tshirt_lora full_eva; do
      python -u evaluate.py --adapter "runs/$r/adapter" --data data/validation.jsonl --no-baseline --out "runs/${r}_val"
    done
    python -u evaluate.py --data data/validation.jsonl --no-baseline --out runs/base_val
    ;;
  *) echo "Usage: bash run_scc.sh {pilot|full|controls}" >&2; exit 2;;
esac
