"""Drive the scripted expert to the insert gate, then let the policy take over."""

import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation


class PoseHandoff:
    def __init__(self, panel, seed, output):
        self.panel = panel
        self.seed = int(seed)
        self.output = Path(output)
        self.expert = None
        self.error = None
        self.phase = "expert"

    def step(self, raw, cfg, progress):
        if self.error is not None or self.phase == "policy":
            return None
        if self.expert is None:
            from .expert import Task1Expert
            self.expert = Task1Expert(self.panel, self.seed, variation=1.0)
        action = self.expert.action(cfg)
        if self.expert.error:
            self.error = self.expert.error
            return None
        if self.expert.state == "INSERT":
            self.phase = "policy"
            record = self._record(raw, progress)
            (self.output / "pose_handoff.json").write_text(json.dumps(record, indent=2))
            return dict(
                fill_history=True,
                hold_action=[0.0] * 7,
                teacher_info=dict(
                    action_source="pose_handoff_hold",
                    expert_state="INSERT",
                ),
            )
        return dict(
            teacher_action=np.asarray(action, dtype=np.float32).tolist(),
            teacher_info=dict(action_source="expert", expert_state=self.expert.state),
        )

    def _record(self, raw, progress):
        metrics = raw["task_truth"]["metrics"]
        socket = np.asarray(metrics["dimm_position_in_socket_m"], dtype=float)
        dimm = np.asarray(raw["task_truth"]["poses"]["dimm"], dtype=float)
        angle = (
            Rotation.from_matrix(self.expert.sR)
            * Rotation.from_quat(dimm[3:]).inv()
        ).magnitude()
        controller = raw.get("controller_state") or {}
        goal = controller.get("goal_position")
        ee = raw.get("ee_position_m")
        return dict(
            sim_time=float(raw["sim_time"]),
            expert_state="INSERT",
            lateral_mm=[float(value) * 1000 for value in socket[:2]],
            lateral_norm_mm=float(np.linalg.norm(socket[:2]) * 1000),
            angle_deg=float(np.degrees(angle)),
            socket_z_mm=float(socket[2]) * 1000,
            progress=[int(value) for value in progress],
            goal_position=None if goal is None else [float(value) for value in goal],
            ee_position_m=None if ee is None else [float(value) for value in ee],
            history_fill_steps=1,
            checkpoint="front_camera_train50_v001/checkpoints/latest.ckpt",
        )
