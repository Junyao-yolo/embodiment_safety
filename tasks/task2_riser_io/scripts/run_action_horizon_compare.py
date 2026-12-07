"""Closed-loop Task2 comparison that changes only n_action_steps.

Uses the official Hybrid epoch-18 EMA, the same 20 reset seeds as
official_dp_best18_v001, DDPM-100, and unfixed diffusion noise.
"""
import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path("/mnt/data2/wjy_SERL/Embodied_Safety")
sys.path.insert(0, str(ROOT))
from learning.bootstrap import configure

configure()
import hydra
from learning.common.policy_server import run_policy_process
from learning.controller.task2_controller import ActionController

DEFAULT_CHECKPOINT = ROOT / "outputs/task2_riser_io/runs/official_dp_current_input_v001/checkpoints/best_ema.pt"
TASK = ROOT / "tasks/task2_riser_io"
BASELINE = ROOT / "outputs/task2_riser_io/evaluations/official_dp_best18_v001/config.json"


def build_config(steps, output, checkpoint):
    baseline = json.loads(BASELINE.read_text())
    return dict(
        task_root=str(TASK),
        scene=str(TASK / "scene/riser_io_success_v014.usda"),
        runtime=json.loads((TASK / "configs/runtime.json").read_text()),
        motion=json.loads((TASK / "configs/motion.json").read_text()),
        thresholds=baseline["thresholds"],
        seeds=baseline["seeds"],
        max_seconds=360.0,
        initial_grasp_timeout_s=90.0,
        fixed_noise=False,
        physics_hz=120,
        n_action_steps=int(steps),
        checkpoint_path=str(checkpoint),
        output_dir=str(output),
        kit_log=str(output / "kit.log"),
        comparison="best18_action_horizon_v001",
        changed_variable="n_action_steps",
        baseline_eval="official_dp_best18_v001",
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, choices=(1, 4, 8), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    args = parser.parse_args()
    output = args.output
    progress_path = output / "progress.json"
    if progress_path.exists():
        progress = json.loads(progress_path.read_text())
        if progress.get("status") == "COMPLETE":
            print(json.dumps({"output": str(output), "status": "already_complete"}), flush=True)
            return
    output.mkdir(parents=True, exist_ok=True)
    config = build_config(args.steps, output, args.checkpoint)
    (output / "config.json").write_text(json.dumps(config, indent=2))
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if "model" not in payload or "official_policy" not in payload.get("config", {}):
        raise ValueError("Checkpoint is missing the official policy weights")
    from learning.controller.task2_vision import apply_saved_vision
    policy = hydra.utils.instantiate(payload["config"]["official_policy"])
    apply_saved_vision(policy, payload["config"])
    policy.load_state_dict(payload["model"], strict=True)
    del payload
    policy = policy.cuda().eval()
    policy.n_action_steps = args.steps
    controller = ActionController(policy, fixed_noise=False)
    summary = run_policy_process(
        [
            "/mnt/data2/isaacsim-5.0.0/python.sh",
            "-B",
            "-u",
            str(TASK / "sim/run_sim.py"),
            "--config",
            str(output / "config.json"),
        ],
        controller,
        output / "sim.log",
    )
    (output / "runner_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({"output": str(output), "steps": args.steps, "summary": summary}), flush=True)


if __name__ == "__main__":
    main()
