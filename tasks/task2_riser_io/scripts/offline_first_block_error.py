"""Paired first-block error on validation approach and grasp observations."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path("/mnt/data2/wjy_SERL/Embodied_Safety")
sys.path.insert(0, str(ROOT))
from learning.bootstrap import configure

configure()
import hydra

CAMERAS = ("external", "wrist_left", "wrist_right")


def windows(manifest):
    rows = []
    for episode in manifest["episodes"]:
        if episode["split"] == "train":
            continue
        path = Path(episode["path"])
        phases = json.loads((path / "episode.json").read_text())["phases"]
        for index, phase in enumerate(phases):
            if phase in ("approach", "grasp"):
                rows.append((path, index, phase))
    return rows


def observation(path, index):
    state = np.load(path / "state.npy")
    frames = {}
    previous = max(0, index - 1)
    for camera in CAMERAS:
        image = np.load(path / f"{camera}.npy", mmap_mode="r")
        pair = np.stack([image[previous], image[index]]).astype(np.float32) / 255.0
        frames[camera] = torch.from_numpy(np.moveaxis(pair, -1, 1))[None]
    obs = {key: value.cuda() for key, value in frames.items()}
    obs["state"] = torch.from_numpy(state[previous : previous + 1] if index == 0 else state[previous : index + 1]).float()[None].cuda()
    if obs["state"].shape[1] == 1:
        obs["state"] = obs["state"].repeat(1, 2, 1)
    return obs, state[index], np.load(path / "action.npy")[index]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads((ROOT / "outputs/task2_riser_io/data/opposed_v002/prepared/manifest.json").read_text())
    selected = windows(manifest)
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    policy = hydra.utils.instantiate(payload["config"]["official_policy"])
    policy.load_state_dict(payload["model"], strict=True)
    policy.cuda().eval()
    generator = torch.Generator(device="cuda")
    policy.kwargs["generator"] = generator
    joint_errors = []
    width_errors = []
    by_phase = {}
    for number, (path, index, phase) in enumerate(selected):
        obs, state, absolute = observation(path, index)
        generator.manual_seed(1729 + number)
        with torch.no_grad():
            predicted = policy.predict_action(obs)["action"][0, 0].cpu().numpy()
        pred = predicted.reshape(6, 8)
        truth = absolute.reshape(6, 8)
        integrated = pred.copy()
        integrated[:, :7] = state[15:22] + np.cumsum(pred[:, :7], axis=0)
        joint_errors.append(np.abs(integrated[:, :7] - truth[:, :7]))
        width_errors.append(np.abs(pred[:, 7] - truth[:, 7]))
        by_phase.setdefault(phase, []).append(len(joint_errors) - 1)
    joint = np.concatenate([item.reshape(-1) for item in joint_errors])
    width = np.concatenate(width_errors)
    phase_report = {}
    for phase, ids in by_phase.items():
        phase_width = np.concatenate([width_errors[i] for i in ids])
        phase_report[phase] = dict(windows=len(ids), gripper_width_mae_mm=float(phase_width.mean() * 1000))
    report = dict(
        checkpoint=str(args.checkpoint),
        step=payload.get("step"),
        epoch=payload.get("epoch"),
        windows=len(selected),
        sampling="DDPM 100, paired generator seed 1729+window",
        joint_mae_rad=float(joint.mean()),
        joint_mae_deg=float(np.degrees(joint.mean())),
        gripper_width_mae_mm=float(width.mean() * 1000),
        phases=phase_report,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps({key: report[key] for key in ("windows", "joint_mae_deg", "gripper_width_mae_mm", "phases")}), flush=True)


if __name__ == "__main__":
    main()
