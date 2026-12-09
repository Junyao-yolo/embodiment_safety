"""Evaluate numeric-observation DP-BC on stock randomized Forge NutThread."""
import argparse
import json
from collections import deque
from multiprocessing.connection import Connection
from pathlib import Path
import numpy as np
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task-id", default="Isaac-Forge-NutThread-Direct-v0")
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--num-envs", type=int, required=True)
parser.add_argument("--episodes", type=int, required=True)
parser.add_argument("--seed", type=int, required=True)
parser.add_argument("--synthetic-views",action="store_true")
parser.add_argument("--fd", type=int, required=True)
args = parser.parse_args()
app = AppLauncher(headless=True).app

import torch
from isaaclab.utils.math import axis_angle_from_quat
from isaaclab_tasks.direct.forge.forge_env import ForgeEnv
from isaaclab_tasks.utils import parse_env_cfg
from eval_trace import EvalTrace

TASK = args.task_id


class NutThread(ForgeEnv):
    def _log_factory_metrics(self, rew_dict, curr_successes):
        super()._log_factory_metrics(rew_dict, curr_successes)
        self.last_success = curr_successes.clone()

    def dp_obs(self):
        state = torch.cat([self.fingertip_midpoint_pos, axis_angle_from_quat(self.fingertip_midpoint_quat),
                           self._robot.data.joint_pos[:, -2:]], dim=-1)
        return {k:v.cpu().numpy().copy() for k,v in
                (("state", state), ("ft", self.force_sensor_smooth), ("ft_noisy", self.noisy_force))}


def main():
    cfg = parse_env_cfg(TASK, device="cuda:0", num_envs=args.num_envs)
    cfg.seed = args.seed
    env = NutThread(cfg)
    trace = EvalTrace(args.output, env)
    results = []
    with Connection(args.fd) as conn, torch.inference_mode():
        while len(results) < args.episodes:
            seed = args.seed + len(results) // args.num_envs
            env.reset(seed=seed)
            previous = None
            pending = deque()
            while True:
                current = env.dp_obs()
                if not pending:
                    first = previous is None
                    previous = current if first else previous
                    packet = {k:np.stack([previous[k], current[k]], axis=1) for k in current}
                    if args.synthetic_views:
                        fixture = env.fixed_pos if TASK == "Isaac-Forge-NutThread-Direct-v0" else torch.cat((env.fixed_pos, env.fixed_quat), dim=-1)
                        packet["scene"] = (first, fixture.cpu().numpy().copy())
                    conn.send(packet)
                    pending.extend(np.moveaxis(conn.recv(), 1, 0))
                previous = current
                action = torch.as_tensor(pending.popleft(), device=env.device)
                if action.shape != (args.num_envs, 7) or not torch.isfinite(action).all():
                    raise ValueError("DP returned an invalid Forge action")
                _, _, terminated, truncated, _ = env.step(action.clamp(-1, 1))
                done = terminated | truncated
                if done.any():
                    assert done.all()
                    break
            rows = trace.finish(seed, min(args.num_envs, args.episodes-len(results)))
            assert [r["terminal_success"] for r in rows] == env.last_success.tolist()[:len(rows)]
            results.extend(rows)
            successes = sum(r["terminal_success"] for r in results)
            report = dict(task=TASK, completed=len(results), successes=successes, episodes=results)
            (args.output/"summary.json").write_text(json.dumps(report, indent=2))
            print(f"terminal successes {successes}/{len(results)}", flush=True)
        conn.send(None)
    env.close()


if __name__ == "__main__":
    main()
    app.close()
