#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PATH=/home/ufdwaa/anaconda3/envs/robodiff/bin:$PATH
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1
export WANDB_MODE=disabled
mkdir -p logs
python -u train.py --dataset prepared/pilot20 --variant A --seed 0 --output runs/A_seed0 2>&1 | tee logs/A_seed0.log
