#!/usr/bin/env bash
#$ -cwd
#$ -l gpus=1
#$ -l gpu_memory=80G
#$ -l h_rt=12:00:00
#$ -pe omp 8
#$ -j y
set -euo pipefail
module load academic-ml/fall-2026
export OMP_NUM_THREADS=8
hostname
nvidia-smi
df -h /scratch
bash run_scc.sh "${1:-pilot}"
