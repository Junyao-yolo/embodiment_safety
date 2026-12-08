#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
TASK=tasks/forge/nut_thread
RUN="$PWD/outputs/runs/forge/nut_thread/diffusion_policy/synthetic_image100_seed42"
RENDER="$HOME/anaconda3/envs/safevla/bin/python"
PY="$PWD/algos/diffusion_policy/.venv/bin/python"
mkdir -p "$RUN"
OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl "$RENDER" "$TASK/render_views.py" --start 1 --stop 110 > "$RUN/render.log" 2>&1
"$RENDER" "$TASK/image_cache.py" > "$RUN/prepare.log" 2>&1
"$PY" -u train.py task=forge_nut_thread_synthetic_image "hydra.run.dir=$RUN/train" \
  'policy.down_dims=[128,256,512]' dataloader.batch_size=32 val_dataloader.batch_size=32 \
  dataloader.num_workers=2 val_dataloader.num_workers=2 training.num_epochs=10 training.checkpoint_every=2 \
  training.tqdm_interval_sec=30 +training.bf16=true checkpoint.topk.k=1 checkpoint.topk.mode=min \
  checkpoint.topk.monitor_key=val_loss 'checkpoint.topk.format_str="best-{epoch:04d}-{val_loss:.6f}.ckpt"' > "$RUN/train.log" 2>&1
"$PY" -u eval.py -c "$RUN/train/checkpoints/latest.ckpt" -o "$RUN/test" task.env_runner.n_test=1007 task.env_runner.num_envs=32 > "$RUN/test.log" 2>&1
