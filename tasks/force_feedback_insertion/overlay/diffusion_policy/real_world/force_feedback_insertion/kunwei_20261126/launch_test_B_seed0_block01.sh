#!/usr/bin/env bash
set -o pipefail
printf '%s\n' 'B_seed0：连续测试 20 条；保留已有结果，从下一条继续。'
docker exec -it -e DISPLAY=:1 -e XAUTHORITY=/tmp/ns_reward_manual.xauth -e JAX_PLATFORMS=cpu zbr_franka bash /mnt/data2/wjy_SERL/Embodied_Safety/third_party/diffusion_policy/diffusion_policy/real_world/force_feedback_insertion/run.sh evaluate5 --start /mnt/data2/wjy_SERL/Embodied_Safety/third_party/diffusion_policy/diffusion_policy/real_world/force_feedback_insertion/kunwei_20261126/start.json --settings /mnt/data2/wjy_SERL/Embodied_Safety/third_party/diffusion_policy/diffusion_policy/real_world/force_feedback_insertion/kunwei_20261126/settings.json --checkpoint /mnt/data2/wjy_SERL/Embodied_Safety/third_party/diffusion_policy/diffusion_policy/real_world/force_feedback_insertion/kunwei_20261126/runs/B_seed0/checkpoints/epoch=0065-val_loss=0.026768.ckpt --socket /mnt/data2/wjy_SERL/dp_kw_B0.sock --phase test --configuration-prefix normal_round01 --rollout-seed-start 0 --trials 20 --batch-size 20 --model-trials 20 --trial-offset 0 --output-root /mnt/data2/wjy_SERL/Embodied_Safety/third_party/diffusion_policy/diffusion_policy/real_world/force_feedback_insertion/kunwei_20261126/evaluation/normal20/B_seed0/block01 2>&1 | tee -a /mnt/data2/wjy_SERL/Embodied_Safety/third_party/diffusion_policy/diffusion_policy/real_world/force_feedback_insertion/kunwei_20261126/logs/test_B_seed0_block01.log
trial_status=${PIPESTATUS[0]}
printf '\n测试进程已结束，退出码 %s。按 Enter 关闭窗口。\n' "$trial_status"
read -r
exit "$trial_status"
