#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
dp=outputs/runs/forge/nut_thread/diffusion_policy
until [[ -s "$dp/synthetic_image100_seed42_100epochs/test/eval_log.json" ]]; do sleep 60; done
"$HOME/anaconda3/envs/safevla/bin/python" tasks/forge/nut_thread/make_study_report.py
