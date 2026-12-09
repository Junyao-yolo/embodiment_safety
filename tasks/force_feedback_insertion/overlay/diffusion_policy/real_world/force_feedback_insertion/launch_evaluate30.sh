#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
trap 'tmux wait-for -S dp_normal30_finished' EXIT
bash run.sh evaluate30 --start starts/ready01.json --socket /mnt/data2/wjy_SERL/dp_A0.sock
