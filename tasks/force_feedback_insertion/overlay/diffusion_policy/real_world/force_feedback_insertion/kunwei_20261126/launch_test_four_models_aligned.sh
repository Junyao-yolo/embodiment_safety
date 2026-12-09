#!/usr/bin/env bash
set -o pipefail
/mnt/data2/wjy_SERL/Embodied_Safety/algos/diffusion_policy/.venv/bin/python -u /mnt/data2/wjy_SERL/Embodied_Safety/third_party/diffusion_policy/diffusion_policy/real_world/force_feedback_insertion/evaluate_models.py --run-dir /mnt/data2/wjy_SERL/Embodied_Safety/third_party/diffusion_policy/diffusion_policy/real_world/force_feedback_insertion/kunwei_20261126 --evaluation-root /mnt/data2/wjy_SERL/Embodied_Safety/third_party/diffusion_policy/diffusion_policy/real_world/force_feedback_insertion/kunwei_20261126/evaluation/normal20_camera_aligned_20261127 --manifest /mnt/data2/wjy_SERL/Embodied_Safety/third_party/diffusion_policy/diffusion_policy/real_world/force_feedback_insertion/kunwei_20261126/evaluation/normal20_camera_aligned_20261127/frozen_models.json --configuration-prefix normal_round02 2>&1 | tee -a /mnt/data2/wjy_SERL/Embodied_Safety/third_party/diffusion_policy/diffusion_policy/real_world/force_feedback_insertion/kunwei_20261126/evaluation/normal20_camera_aligned_20261127/test_queue.log
trial_status=${PIPESTATUS[0]}
printf '\n四模型测试队列已结束，退出码 %s。按 Enter 关闭窗口。\n' "$trial_status"
read -r
exit "$trial_status"
