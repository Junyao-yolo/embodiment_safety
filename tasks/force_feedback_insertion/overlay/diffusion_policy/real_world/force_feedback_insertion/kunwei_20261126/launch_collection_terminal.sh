#!/usr/bin/env bash
set -o pipefail
docker exec -it -e DISPLAY=:1 -e XAUTHORITY=/tmp/ns_reward_manual.xauth -e JAX_PLATFORMS=cpu zbr_franka bash /mnt/data2/wjy_SERL/Embodied_Safety/third_party/diffusion_policy/diffusion_policy/real_world/force_feedback_insertion/kunwei_20261126/run.sh collect 2>&1 | tee /mnt/data2/wjy_SERL/Embodied_Safety/third_party/diffusion_policy/diffusion_policy/real_world/force_feedback_insertion/kunwei_20261126/logs/collection_terminal.log
collection_status=${PIPESTATUS[0]}
printf '\n采集进程已结束，退出码 %s。日志已保存。按 Enter 关闭窗口。\n' "$collection_status"
read -r
exit "$collection_status"
