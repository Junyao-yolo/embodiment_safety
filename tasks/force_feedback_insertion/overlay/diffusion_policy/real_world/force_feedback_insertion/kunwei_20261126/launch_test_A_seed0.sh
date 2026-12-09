#!/usr/bin/env bash
set -o pipefail
/mnt/data2/wjy_SERL/Embodied_Safety/algos/diffusion_policy/.venv/bin/python -u /mnt/data2/wjy_SERL/Embodied_Safety/third_party/diffusion_policy/diffusion_policy/real_world/force_feedback_insertion/evaluate_models.py --run-dir /mnt/data2/wjy_SERL/Embodied_Safety/third_party/diffusion_policy/diffusion_policy/real_world/force_feedback_insertion/kunwei_20261126 --models A_seed0 2>&1 | tee -a /mnt/data2/wjy_SERL/Embodied_Safety/third_party/diffusion_policy/diffusion_policy/real_world/force_feedback_insertion/kunwei_20261126/logs/test_A_seed0_20261127.log
trial_status=${PIPESTATUS[0]}
printf "\nA_seed0 测试已结束，退出码 %s。按 Enter 关闭窗口。\n" "$trial_status"
read -r
exit "$trial_status"
