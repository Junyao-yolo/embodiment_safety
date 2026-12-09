#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PATH=/home/ufdwaa/anaconda3/envs/robodiff/bin:$PATH
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1
mkdir -p logs
python -u policy_server.py \
  --checkpoint runs/A_seed0/checkpoints/epoch=0071-val_loss=0.030655.ckpt \
  --socket /mnt/data2/wjy_SERL/dp_A0.sock --device cuda:0 2>&1 | tee logs/policy_A0.log
