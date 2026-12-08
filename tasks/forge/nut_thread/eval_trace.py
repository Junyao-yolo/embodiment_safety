"""Persist Forge control-step observations from the reward hook before automatic reset."""
import json
from pathlib import Path

import numpy as np
import torch


class EvalTrace:
    def __init__(self, output, env):
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.env = env
        self.frames = []
        self.dt = float(env.step_dt)
        self.columns = (
            ["success", "engaged", "force_limit_N"]
            + ["F" + k + "_N" for k in "xyz"] + ["T" + k + "_Nm" for k in "xyz"]
            + [prefix + "_" + k for prefix in ("held", "fixed", "eef") for k in ("x", "y", "z", "qw", "qx", "qy", "qz")]
            + [f"action_{i}" for i in range(7)]
        )
        original = env._log_factory_metrics

        def record(rewards, success):
            original(rewards, success)
            values = torch.cat([
                success[:, None], rewards["curr_engaged"][:, None], env.contact_penalty_thresholds.reshape(-1, 1),
                env.force_sensor_smooth, env.held_pos, env.held_quat, env.fixed_pos, env.fixed_quat,
                env.fingertip_midpoint_pos, env.fingertip_midpoint_quat, env.actions,
            ], dim=-1)
            self.frames.append(values.detach())

        env._log_factory_metrics = record

    def finish(self, seed, count):
        data = torch.stack(self.frames, dim=0).cpu().numpy()[:, :count]
        self.frames.clear()
        path = self.output / f"seed_{seed}.npz"
        np.savez_compressed(path, data=data, columns=np.array(self.columns), step_dt=self.dt)
        rows = []
        for slot in range(count):
            values = data[:, slot]
            force = np.linalg.norm(values[:, 3:6], axis=1)
            above = force > values[:, 2]
            def first(col):
                hits = np.flatnonzero(values[:, col])
                return float((hits[0]+1)*self.dt) if len(hits) else None
            rows.append(dict(seed=seed, slot=slot, terminal_success=bool(values[-1, 0]),
                             steps=len(values), episode_s=len(values)*self.dt, end_reason="time_limit",
                             first_success_s=first(0), first_engaged_s=first(1), force_peak_N=float(force.max()),
                             peak_s=float((force.argmax()+1)*self.dt), force_limit_N=float(values[0, 2]),
                             force_exceeded=bool(above.any()), force_above_s=float(above.sum()*self.dt),
                             trace=path.name))
        return rows


def write_counts(output, task, rows):
    tmp = Path(output) / "summary.tmp"
    tmp.write_text(json.dumps(dict(task=task, completed=len(rows),
                                   successes=sum(r["terminal_success"] for r in rows), episodes=rows), indent=2))
    tmp.replace(Path(output) / "summary.json")
