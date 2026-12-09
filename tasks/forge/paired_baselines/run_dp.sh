#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../../.."
task=$1
method=$2
data="$PWD/outputs/datasets/forge/$task/public100"
run="$PWD/outputs/runs/forge/$task/diffusion_policy/${method}100_seed42_100epochs"
mkdir -p "$run"
exec 8>"$PWD/outputs/runs/forge/paired_training.lock"
exec 9>"$PWD/outputs/runs/forge/paired_isaac.lock"
if [[ ! -s "$data/numeric_features.json" ]]; then
  "$HOME/anaconda3/envs/safevla/bin/python" tasks/forge/paired_baselines/prepare.py "$task"
fi
if [[ "$method" == synthetic_image && ! -s "$data/wrist_image_128.npy" ]]; then
  bash tasks/forge/paired_baselines/render.sh "$task"
fi
flock 8
if [[ ! -s "$run/selection.json" ]]; then bash tasks/forge/nut_thread/run100epochs.sh "$method" train "$task"; fi
flock -u 8
flock 9
bash tasks/forge/nut_thread/run100epochs.sh "$method" test "$task"
