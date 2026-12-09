#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
method=$1
phase=$2
slug=${3:-nut_thread}
case "$method" in
  lowdim) task=forge_$slug; batch=128 ;;
  synthetic_image) task=forge_${slug}_synthetic_image; batch=32 ;;
  *) exit 2 ;;
esac
py="$PWD/algos/diffusion_policy/.venv/bin/python"
data="$PWD/outputs/datasets/forge/nut_thread/public100_synthetic_views"
if [[ "$slug" != nut_thread ]]; then data="$PWD/outputs/datasets/forge/$slug/public100"; fi
run="$PWD/outputs/runs/forge/$slug/diffusion_policy/${method}100_seed42_100epochs"
mkdir -p "$run"
if [[ "$phase" == train ]]; then
  "$py" -u train.py task="$task" "hydra.run.dir=$run/train" "task.dataset.directory=$data" \
    'policy.down_dims=[128,256,512]' dataloader.batch_size="$batch" val_dataloader.batch_size="$batch" \
    dataloader.num_workers=2 val_dataloader.num_workers=2 training.num_epochs=100 training.checkpoint_every=1 \
    training.val_every=1 training.tqdm_interval_sec=30 +training.bf16=true +training.fixed_eval_policy_val_seed=42 \
    checkpoint.save_last_ckpt=false checkpoint.topk.k=1 checkpoint.topk.mode=min checkpoint.topk.monitor_key=val_loss \
    'checkpoint.topk.format_str="best-{epoch:04d}-{val_loss:.8f}.ckpt"' > "$run/train.log" 2>&1
  "$py" - "$run" <<'PY'
import json,sys
from pathlib import Path
r=Path(sys.argv[1])
rows=[json.loads(l) for l in (r/'train/logs.json.txt').read_text().splitlines() if '"val_loss"' in l]
assert [x['epoch'] for x in rows] == list(range(100))
m=min(rows,key=lambda x:x['val_loss'])
p=r/'train/checkpoints'/('best-{epoch:04d}-{val_loss:.8f}.ckpt'.format(**m))
assert p.is_file()
(r/'selection.json').write_text(json.dumps(dict(epoch=m['epoch']+1,logged_epoch=m['epoch'],
    val_loss=m['val_loss'],metric='held-out EMA diffusion loss, fixed validation RNG seed 42',
    candidates=len(rows),checkpoint=str(p)),indent=2))
PY
elif [[ "$phase" == test ]]; then
  exec 9>"$run/evaluation.lock"
  flock 9
  if [[ -s "$run/test/eval_log.json" ]]; then exit 0; fi
  ckpt=$("$py" -c 'import sys,json;print(json.load(open(sys.argv[1]))["checkpoint"])' "$run/selection.json")
  "$py" -u eval.py -c "$ckpt" -o "$run/test" task.env_runner.n_test=1007 task.env_runner.num_envs=32 > "$run/test.log" 2>&1
else
  exit 2
fi
