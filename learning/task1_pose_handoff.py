"""Hand the old 50-demo checkpoint an expert-aligned insert pose."""

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from learning.bootstrap import configure

configure()

import dill
import hydra
import torch
from omegaconf import OmegaConf

OmegaConf.register_new_resolver("eval", eval, replace=True)

from learning.common.policy_server import run_policy_process
from learning.controller.task1_controller import Task1Controller

ROOT = Path("/mnt/data2/wjy_SERL/Embodied_Safety")
CHECKPOINT = Path(
    os.environ.get(
        "TASK1_HANDOFF_CKPT",
        str(
            ROOT
            / "outputs/runs/task1/diffusion_policy/front_camera_train50_v001/checkpoints/latest.ckpt"
        ),
    )
)
OUTPUT = Path(
    os.environ.get(
        "TASK1_HANDOFF_OUT",
        str(ROOT / "outputs/runs/task1/diffusion_policy/pose_handoff_oldckpt_v001"),
    )
)
SEED = int(os.environ.get("TASK1_HANDOFF_SEED", "2026112801"))


def main():
    trial_index = None
    if OUTPUT.name.startswith("trial_"):
        trial_index = int(OUTPUT.name.split("_", 1)[1])
    split_path = OUTPUT.parent / "parallel_split.json"
    if (
        trial_index is not None
        and split_path.is_file()
        and os.environ.get("TASK1_HANDOFF_PARALLEL_OWNER") != "high"
        and trial_index > json.loads(split_path.read_text())["primary_max"]
    ):
        print(f"defer {OUTPUT.name} to the high worker", flush=True)
        return
    episode = OUTPUT / "eval/episode_01"
    episode.parent.mkdir(parents=True, exist_ok=True)
    if episode.exists():
        raise SystemExit(f"Handoff output already exists: {episode}")
    payload = torch.load(CHECKPOINT, map_location="cpu", pickle_module=dill, weights_only=False)
    policy = hydra.utils.instantiate(payload["cfg"].policy)
    policy.load_state_dict(payload["state_dicts"]["ema_model"])
    del payload
    policy.cuda().eval()
    controller = Task1Controller(policy, "current")
    env = os.environ.copy()
    for name in (
        "TASK1_DIAGNOSTIC_STOP_STAGE",
        "TASK1_NATIVE_PROFILE",
        "TASK1_WINDOW_GATES",
        "TASK1_DAGGER_REFERENCES",
        "TASK1_CONTACT_RECOVERY",
    ):
        env.pop(name, None)
    env.update(
        TASK1_POLICY_BACKEND="diffusion_policy_workspace",
        TASK1_EVAL="1",
        TASK1_DP_ACTION_STEPS=str(policy.n_action_steps),
        TASK1_ONLINE_LEARN="0",
        TASK1_MAX_STEPS="1800",
        TASK1_SMOKE="0",
        TASK1_EPISODE_SEED=str(SEED),
        TASK1_SAFETY_MODE="warn",
        TASK1_DP_INPUT_VARIANT="current",
        TASK1_EXECUTION_VARIANT="batched_io",
        TASK1_GOAL_LEAD_HORIZON_S=".25",
        TASK1_MAX_FREE_GOAL_LEAD_M=".03",
        TASK1_IK_ROTATION_TOLERANCE_RAD=".002",
        TASK1_POSE_HANDOFF="1",
    )
    summary = run_policy_process(
        [
            "/mnt/data2/isaacsim-5.0.0/python.sh",
            "-B",
            str(ROOT / "tools/task1_execution_v004/actor.py"),
            str(episode),
        ],
        controller,
        OUTPUT / "actor.log",
        env=env,
        wall_seconds=2700,
    )
    (OUTPUT / "server_summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
