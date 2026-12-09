"""Run the remaining NutThread jobs on ufdwaa and publish the report."""
import argparse
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time


TASK = Path(__file__).resolve().parent
PROJECT = TASK.parents[2]
RUN = PROJECT / "outputs/runs/forge/nut_thread"
DP = RUN / "diffusion_policy"
LOW10 = DP / "lowdim100_seed42"
LOW100 = DP / "lowdim100_seed42_100epochs"
RGB10 = DP / "synthetic_image100_seed42"
RGB100 = DP / "synthetic_image100_seed42_100epochs"
PPO = RUN / "ppo_expert_epoch300"
PY = PROJECT / "algos/diffusion_policy/.venv/bin/python"
REPORT = PROJECT / "docs/forge/nut_thread/Forge_NutThread_2026-12-08.md"
STATUS = RUN / "overnight_status.json"


def stamp():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def load(path):
    return json.loads(path.read_text())


def evaluation(run):
    results = run / "test/rollouts/summary.json"
    metric = run / "test/eval_log.json"
    if not results.exists() or (run != PPO and not metric.exists()):
        return False
    report = load(results)
    return (report["completed"] == 1007 and len(report["episodes"]) == 1007
            and (run == PPO or load(metric)["metrics"]["test/episodes"] == 1007))


def watch_existing(run, pid):
    if evaluation(run):
        return
    if not pid:
        raise RuntimeError(f"Missing running evaluator for {run}")
    while Path(f"/proc/{pid}").exists():
        if evaluation(run):
            return
        time.sleep(15)
    if not evaluation(run):
        raise RuntimeError(f"Evaluation stopped before completion: {run}")


def run_job(args, logfile, env=None):
    with logfile.open("a") as stream:
        subprocess.run(list(map(str, args)), cwd=PROJECT, env=env,
                       stdout=stream, stderr=subprocess.STDOUT, check=True)


def rgb10():
    if evaluation(RGB10):
        return
    run_job([PY, "-u", "eval.py", "-c", RGB10/"train/checkpoints/latest.ckpt",
             "-o", RGB10/"test", "task.env_runner.n_test=1007", "task.env_runner.num_envs=32"],
            RGB10/"test.log")
    if not evaluation(RGB10):
        raise RuntimeError("Incomplete RGB 10-epoch evaluation")


def ppo():
    if not evaluation(PPO):
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None,[str(TASK),os.getenv("PYTHONPATH")])))
        run_job(["bash", TASK/"isaac.sh", PPO/"play_counted.py", "--task", "Isaac-Forge-NutThread-Direct-v0",
                 "--checkpoint", PROJECT/"outputs/datasets/forge/nut_thread/expert/teacher.pth",
                 "--num_envs","32","--seed","990000","--headless","agent.params.config.player.deterministic=true"],
                PPO/"test.log",env)
    if not evaluation(PPO):
        raise RuntimeError("Incomplete PPO evaluation")
    (PPO/"test/complete").touch()


def train_visual():
    if not (RGB100/"selection.json").exists():
        run_job(["bash", TASK/"run100epochs.sh", "synthetic_image", "train"], RGB100/"pipeline.log")
    selection=load(RGB100/"selection.json")
    if selection["candidates"] != 100 or not Path(selection["checkpoint"]).is_file():
        raise RuntimeError("Missing selected RGB checkpoint")


def test_visual():
    if not evaluation(RGB100):
        run_job(["bash", TASK/"run100epochs.sh","synthetic_image","test"], RGB100/"pipeline.log")
    if not evaluation(RGB100):
        raise RuntimeError("Incomplete RGB 100-epoch evaluation")


def report():
    run_job([Path.home()/"anaconda3/envs/safevla/bin/python", TASK/"make_study_report.py"], RUN/"report.log")
    if not REPORT.is_file():
        raise RuntimeError("Report generation did not produce the Markdown file")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--low10-pid", type=int)
    parser.add_argument("--low14-pid", type=int)
    parser.add_argument("--rgb10-pid", type=int)
    args=parser.parse_args()
    # A new GPU workload takes the place of a finished workload.
    jobs={
        "lowdim_10_test": ([], lambda:watch_existing(LOW10,args.low10_pid)),
        "lowdim_epoch14_test": ([], lambda:watch_existing(LOW100,args.low14_pid)),
        "rgb_10_test": (["lowdim_10_test"], lambda:watch_existing(RGB10,args.rgb10_pid) if args.rgb10_pid else rgb10()),
        "rgb_100_train": ([], train_visual),
        "ppo_test": (["lowdim_epoch14_test","rgb_10_test"], ppo),
        "rgb_selected_test": (["rgb_100_train"], test_visual),
        "report": (["lowdim_10_test","lowdim_epoch14_test","rgb_10_test","ppo_test","rgb_selected_test"],report),
    }
    states={name:"queued" for name in jobs}
    errors={}
    def set_state(name,value):
        states[name]=value
        tmp=STATUS.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(updated=stamp(),pid=os.getpid(),jobs=states,errors=errors),indent=2))
        tmp.replace(STATUS)
        print(stamp(),name,value,errors.get(name,""),flush=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures={}
        while True:
            for name,(deps,fn) in jobs.items():
                if states[name]!="queued":
                    continue
                if name=="rgb_100_train" and not (states["lowdim_10_test"]=="complete" and
                        any(states[k]=="complete" for k in ("lowdim_epoch14_test","rgb_10_test"))):
                    continue
                if any(states[d]!="complete" for d in deps):
                    continue
                set_state(name,"running")
                futures[pool.submit(fn)]=name
            if not futures:
                break
            completed,_=wait(futures,return_when=FIRST_COMPLETED)
            for f in completed:
                name=futures.pop(f)
                try:
                    f.result()
                    set_state(name,"complete")
                except Exception as exc:
                    errors[name]=str(exc)
                    set_state(name,"failed")
    if errors:
        raise SystemExit(1)


if __name__=="__main__":
    with (RUN/"overnight.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main()
