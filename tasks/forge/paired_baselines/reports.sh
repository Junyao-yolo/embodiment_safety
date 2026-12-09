#!/usr/bin/env bash
set -ue
cd "$(dirname "$0")/../../.."
for task in peg_insert gear_mesh; do
 (
  d="$PWD/outputs/runs/forge/$task"
  until test -f "$d/diffusion_policy/lowdim100_seed42_100epochs/test/eval_log.json" && test -f "$d/diffusion_policy/synthetic_image100_seed42_100epochs/test/eval_log.json" && python3 -c 'import json,sys;sys.exit(json.load(open(sys.argv[1]))["completed"]!=1007)' "$d/ppo_expert/test/rollouts/summary.json" 2>/dev/null; do sleep 120; done
  "$HOME/anaconda3/bin/python" tasks/forge/paired_baselines/report.py "$task"
 ) &
done
wait
