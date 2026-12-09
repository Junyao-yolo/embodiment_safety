"""Evaluate a checkpoint with physics and policy inference in their native runtimes."""
from contextlib import ExitStack, contextmanager
import json
import os
import socket
import subprocess
from multiprocessing.connection import Connection
from pathlib import Path

import numpy as np
import torch
from diffusion_policy.env_runner.base_image_runner import BaseImageRunner


@contextmanager
def worker(command, logfile, env=None):
    parent, child=socket.socketpair()
    with logfile.open("w") as log, Connection(parent.detach()) as link:
        with child:
            process=subprocess.Popen([*map(str,command),"--fd",str(child.fileno())],
                pass_fds=(child.fileno(),),stdout=log,stderr=subprocess.STDOUT,env=env)
        try:
            yield link
            if process.wait() != 0:
                raise RuntimeError(f"Worker failed, see {logfile}")
        finally:
            if process.poll() is None:
                link.close()
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


def save_case_observations(output, last_frames):
    """Save the last observation shown to the visual policy for each observed outcome."""
    if last_frames is None:
        return
    from PIL import Image
    import numpy as np
    rows = json.loads((output/"summary.json").read_text())["episodes"]
    seed = rows[-1]["seed"]
    for row in reversed(rows):
        if row["seed"] != seed:
            break
        label = f"success{int(row['terminal_success'])}_over{int(row['force_exceeded'])}"
        directory = output/"observations"/label
        if directory.exists():
            continue
        directory.mkdir(parents=True)
        slot = row["slot"]
        pair = np.concatenate([last_frames[key][slot, -1] for key in ("image", "wrist_image")], axis=1)
        Image.fromarray(pair).save(directory/f"seed_{seed}_slot_{slot}.png")


class NutThreadRunner(BaseImageRunner):
    def __init__(self, output_dir, n_test=0, test_start_seed=990000, num_envs=4, synthetic_views=False, task_id="Isaac-Forge-NutThread-Direct-v0"):
        super().__init__(output_dir)
        self.n_test = n_test
        self.task_id = task_id
        self.seed = test_start_seed
        self.num_envs = num_envs
        self.synthetic_views = synthetic_views

    @torch.no_grad()
    def run(self, policy):
        if self.n_test == 0:
            return {}
        root = Path(__file__).resolve().parents[2]
        task = root/"tasks/forge/nut_thread"
        output = Path(self.output_dir)/"rollouts"
        output.mkdir(parents=True,exist_ok=True)
        torch.manual_seed(self.seed)
        command = ["bash",task/"isaac.sh",task/"rollout.py","--task-id",self.task_id,"--episodes",self.n_test,
                   "--num-envs",self.num_envs,"--output",output,"--seed",self.seed]
        with ExitStack() as stack:
            if self.synthetic_views:
                command.append("--synthetic-views")
                render_py=Path.home()/"anaconda3/envs/safevla/bin/python"
                render=stack.enter_context(worker([render_py,task/"live_views.py","--task-id",self.task_id],output/"views.log",
                    {**os.environ,"OPENBLAS_NUM_THREADS":"1","MUJOCO_GL":"egl"}))
            sim=stack.enter_context(worker(command,output/"isaac.log"))
            last_frames = None
            while (raw:=sim.recv()) is not None:
                if self.synthetic_views:
                    if raw["scene"][0]:
                        save_case_observations(output, last_frames)
                    render.send((raw["state"],raw.pop("scene")))
                obs={k:torch.as_tensor(v,device=policy.device) for k,v in raw.items()}
                if self.synthetic_views:
                    last_frames = {key: np.frombuffer(data, dtype=np.uint8).reshape(shape).copy()
                                   for key, (shape, data) in render.recv().items()}
                    for key,frames in last_frames.items():
                        obs[key]=torch.as_tensor(frames,device=policy.device).permute(0,1,4,2,3).float()/255
                sim.send(policy.predict_action(obs)["action"].cpu().numpy())
            if self.synthetic_views:
                save_case_observations(output, last_frames)
                render.send(None)
        report=json.loads((output/"summary.json").read_text())
        return {"test/mean_score":report["successes"]/report["completed"],"test/episodes":report["completed"]}
