#!/usr/bin/env bash
set -euo pipefail
run_dir="$(cd "$(dirname "$0")" && pwd)"
robot_python=/home/cxl/miniconda3/envs/hilserl/bin/python
case "${1:-help}" in
  cameras|spacemouse) exec bash "$run_dir/../run.sh" "$@" ;;
  save-start|baseline|collect|prepare)
    mode="$1"
    shift
    exec "$robot_python" "$run_dir/../kunwei_session.py" "$mode" --run-dir "$run_dir" "$@"
    ;;
  *) printf '%s\n' 'bash run.sh cameras | spacemouse | save-start | baseline | collect | prepare' ;;
esac
