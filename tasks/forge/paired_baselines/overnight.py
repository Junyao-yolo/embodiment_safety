"""Maintain the two FORGE task queues and publish their closed-loop results on ufdwaa."""
import json
import subprocess
import sys
import time
from pathlib import Path

root = Path(__file__).resolve().parents[3]
base = Path("tasks/forge/paired_baselines")
runs = root / "outputs/runs/forge"
jobs = [(task, method) for task in ("peg_insert", "gear_mesh") for method in ("ppo", "lowdim", "synthetic_image")]
attempts = dict.fromkeys(jobs, 0)

def is_running(args):
    target = [str(x) for x in args]
    for entry in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            fields = entry.read_bytes().decode(errors="replace").rstrip("\0").split("\0")
        except OSError:
            continue
        if fields == target:
            return True
    return False

def completed(run, method):
    path = run/"test/rollouts/summary.json"
    try:
        count = json.loads(path.read_text())["completed"]
    except (FileNotFoundError, json.JSONDecodeError):
        return False
    return count == 1007 and (method == "ppo" or (run/"test/eval_log.json").is_file())

while True:
    remaining = []
    for task, method in jobs:
        if method == "ppo":
            run = runs/task/"ppo_expert"
            args = ["bash",base/"expert.sh",task]
        else:
            run = runs/task/"diffusion_policy"/(method+"100_seed42_100epochs")
            args = ["bash",base/"run_dp.sh",task,method]
        if completed(run, method):
            continue
        remaining.append((task, method))
        if is_running(args) or attempts[task,method] >= 2:
            continue
        attempts[task,method] += 1
        if method != "ppo":
            if not (run/"selection.json").exists() and (run/"train").exists():
                (run/"train").rename(run/f"train_interrupted_{time.time_ns()}")
            if (run/"test").exists():
                (run/"test").rename(run/f"test_interrupted_{time.time_ns()}")
        with (run/"job.log").open("a") as log:
            subprocess.Popen(args, cwd=root, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        print(time.ctime(), "restart", task, method, flush=True)
    subprocess.run([sys.executable,base/"table.py"], cwd=root, check=True)
    if not remaining:
        break
    time.sleep(180)
