#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export DISPLAY="${DISPLAY:-:1}"
export XAUTHORITY="${XAUTHORITY:-/tmp/ns_reward_manual.xauth}"
export JAX_PLATFORMS=cpu
export XLA_PYTHON_CLIENT_PREALLOCATE=false
robot_python=/home/cxl/miniconda3/envs/hilserl/bin/python
mode="${1:-help}"
if (( $# )); then shift; fi
case "$mode" in
  kunwei-force) exec "$robot_python" record_kunwei.py "$@" ;;
  force)
    set +u
    source /opt/ros/noetic/setup.bash
    source /home/cxl/catkin_ws/devel/setup.bash
    set -u
    exec /usr/bin/python3 record_force.py "$@"
    ;;
  cameras) exec "$robot_python" check_cameras.py "$@" ;;
  spacemouse) exec "$robot_python" check_spacemouse.py "$@" ;;
  gripper) exec "$robot_python" prepare_gripper.py "$@" ;;
  save-start) exec "$robot_python" capture_start.py "$@" ;;
  collect) exec "$robot_python" collect.py "$@" ;;
  collect20) exec "$robot_python" collect20.py "$@" ;;
  evaluate) exec "$robot_python" evaluate.py "$@" ;;
  evaluate5) exec "$robot_python" evaluate5.py "$@" ;;
  evaluate30) exec "$robot_python" evaluate5.py --trials 30 --batch-size 10 --output-root evaluation/normal30_control_history_v1 "$@" ;;
  prepare) exec "$robot_python" prepare.py "$@" ;;
  *) printf '%s\n' 'bash run.sh cameras | spacemouse | gripper | save-start | force | collect | collect20 | prepare | evaluate | evaluate5 | evaluate30' ;;
esac
