#!/usr/bin/env bash
#$ -cwd
#$ -l gpus=1
#$ -l gpu_c=8.0
#$ -l h_rt=12:00:00
#$ -pe omp 4
#$ -j y
set -euo pipefail
module load academic-ml/fall-2026
export OMP_NUM_THREADS=4
bash run_scc.sh "${1:-pilot}"
