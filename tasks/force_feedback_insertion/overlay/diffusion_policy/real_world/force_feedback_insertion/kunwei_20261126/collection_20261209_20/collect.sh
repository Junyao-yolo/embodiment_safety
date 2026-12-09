#!/bin/bash
cd /mnt/data2/wjy_SERL/Embodied_Safety/third_party/diffusion_policy/diffusion_policy/real_world/force_feedback_insertion/kunwei_20261126/collection_20261209_20
d=(docker exec -it -e DISPLAY=:1 -e XAUTHORITY=/tmp/ns_reward_manual.xauth -e JAX_PLATFORMS=cpu zbr_franka)
while ! "${d[@]}" /home/cxl/miniconda3/envs/hilserl/bin/python -c 'import pyrealsense2 as rs,sys;a={d.get_info(rs.camera_info.serial_number) for d in rs.context().devices};missing={"323622271139","013222070130","230322271990"}-a;print("Missing cameras:",missing);sys.exit(bool(missing))'; do
read -rp '请重新连接缺失相机，然后按 Enter 复查：' || exit 1
done
"${d[@]}" bash /mnt/data2/wjy_SERL/Embodied_Safety/third_party/diffusion_policy/diffusion_policy/real_world/force_feedback_insertion/run.sh collect20 --start /mnt/data2/wjy_SERL/Embodied_Safety/third_party/diffusion_policy/diffusion_policy/real_world/force_feedback_insertion/kunwei_20261126/collection_20261209_20/task_start.json --settings /mnt/data2/wjy_SERL/Embodied_Safety/third_party/diffusion_policy/diffusion_policy/real_world/force_feedback_insertion/kunwei_20261126/collection_20261209_20/settings.json --output-root /mnt/data2/wjy_SERL/Embodied_Safety/third_party/diffusion_policy/diffusion_policy/real_world/force_feedback_insertion/kunwei_20261126/collection_20261209_20/data --group-prefix plug_dec09
rc=$?
if [ "$rc" = 0 ]; then echo '20条已完成。取下插头，清空路径后通知执行还原，目标 return_after_collection.json。'; fi
read -rp '按 Enter 关闭终端。'
