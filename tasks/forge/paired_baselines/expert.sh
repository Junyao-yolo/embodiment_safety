#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
task=$1
case "$task" in
 peg_insert) name=PegInsert; repo=angledusgar/forge-peginsert-v1 ;;
 gear_mesh) name=GearMesh; repo=angledusgar/forge-gearmesh-v1 ;;
esac
run="$PWD/outputs/runs/forge/$task/ppo_expert"
data="$PWD/outputs/datasets/forge/$task/expert"
mkdir -p "$data" "$run"
curl -fsSL --retry 4 --max-time 60 "https://hf-mirror.com/api/models/$repo" -o "$data/source.json"
read -r rev filename < <(python3 -c 'import json,sys;m=json.load(open(sys.argv[1]));print(m["sha"],next(x["rfilename"] for x in m["siblings"] if x["rfilename"].endswith(".pth")))' "$data/source.json")
if [[ ! -s "$data/teacher.pth" ]]; then
 for host in hf-mirror.com huggingface.co; do
   if curl -fLsS --retry 3 --connect-timeout 15 --max-time 900 "https://$host/$repo/resolve/$rev/$filename?download=true" -o "$data/teacher.part"; then
     mv "$data/teacher.part" "$data/teacher.pth"
     break
   fi
 done
fi
test -s "$data/teacher.pth"
cp outputs/runs/forge/nut_thread/ppo_expert_epoch300/play_counted.py "$run/play_counted.py"
exec 9>"$PWD/outputs/runs/forge/paired_isaac.lock"
flock 9
PYTHONPATH="$PWD/tasks/forge/nut_thread${PYTHONPATH:+:$PYTHONPATH}" bash tasks/forge/nut_thread/isaac.sh "$run/play_counted.py" --task "Isaac-Forge-$name-Direct-v0" --checkpoint "$data/teacher.pth" --num_envs 32 --seed 990000 --headless agent.params.config.player.deterministic=true > "$run/test.log" 2>&1
