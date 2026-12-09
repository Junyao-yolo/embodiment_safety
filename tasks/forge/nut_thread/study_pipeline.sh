#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
root="$PWD/outputs/runs/forge/nut_thread"
dp="$root/diffusion_policy"
task="$PWD/tasks/forge/nut_thread"
t="$root/ppo_expert_epoch300"
wait_for_file() { until [[ -s "$1" ]]; do sleep 45; done; }
case "$1" in
 vision-train)
    wait_for_file "$dp/lowdim100_seed42/test/eval_log.json"
    while [[ ! -s "$dp/lowdim100_seed42_100epochs/test/eval_log.json" && ! -s "$dp/synthetic_image100_seed42/test/eval_log.json" ]]; do sleep 30; done
    bash "$task/run100epochs.sh" synthetic_image train ;;
 evaluate)
    wait_for_file "$dp/lowdim100_seed42/test/eval_log.json"
    wait_for_file "$dp/lowdim100_seed42_100epochs/selection.json"
    if [[ ! -s "$dp/lowdim100_seed42_100epochs/test/eval_log.json" ]]; then
        bash "$task/run100epochs.sh" lowdim test
    fi
    wait_for_file "$dp/synthetic_image100_seed42/test/eval_log.json"
    if [[ ! -f "$t/test/complete" ]]; then
      PYTHONPATH="$task${PYTHONPATH:+:$PYTHONPATH}" bash "$task/isaac.sh" "$t/play_counted.py" \
          --task Isaac-Forge-NutThread-Direct-v0 --checkpoint "$PWD/outputs/datasets/forge/nut_thread/expert/teacher.pth" \
          --num_envs 32 --seed 990000 --headless agent.params.config.player.deterministic=true > "$t/test.log" 2>&1
      python3 -c 'import sys,json; assert json.load(open(sys.argv[1]))["completed"] == 1007' "$t/test/rollouts/summary.json"
      touch "$t/test/complete"
    fi
    for method in synthetic_image; do
        run="$dp/${method}100_seed42_100epochs"
        wait_for_file "$run/selection.json"
        if [[ ! -s "$run/test/eval_log.json" ]]; then bash "$task/run100epochs.sh" "$method" test; fi
    done ;;
esac
