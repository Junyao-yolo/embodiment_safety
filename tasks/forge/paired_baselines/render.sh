#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
task=$1
export OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl
py="$HOME/anaconda3/envs/safevla/bin/python"
exec 7>"$PWD/outputs/runs/forge/paired_renderer.lock"
flock 7
"$py" -u tasks/forge/paired_baselines/render.py "$task"
"$py" -u tasks/forge/nut_thread/image_cache.py "$PWD/outputs/datasets/forge/$task/public100"
