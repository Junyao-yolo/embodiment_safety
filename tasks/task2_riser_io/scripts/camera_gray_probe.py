"""Zero-retrain check: gray out cameras and measure the action change."""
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
from learning.controller.task2_vision import apply_saved_vision

CAMERAS = ("external", "wrist_left", "wrist_right")
CHECKPOINT = ROOT / "outputs/task2_riser_io/runs/official_dp_current_input_v001/checkpoints/best_ema.pt"
OUT = ROOT / "outputs/task2_riser_io/reports/baseline_chunk8_diagnosis_v001/camera_gray.json"


def windows():
    manifest = json.loads((ROOT / "outputs/task2_riser_io/data/opposed_v002/prepared/manifest.json").read_text())
    chosen = []
    for episode in manifest["episodes"]:
        if episode["split"] == "train":
            continue
        path = Path(episode["path"])
        phases = json.loads((path / "episode.json").read_text())["phases"]
        for phase in ("approach", "grasp"):
            indexes = [i for i, name in enumerate(phases) if name == phase]
            if not indexes:
                continue
            chosen.append((path, indexes[len(indexes) // 2], phase))
    return chosen


def observation(path, index, state_dim):
    state = np.load(path / "state.npy")
    previous = max(0, index - 1)
    obs = {}
    for camera in CAMERAS:
        image = np.load(path / f"{camera}.npy", mmap_mode="r")
        pair = np.stack([image[previous], image[index]]).astype(np.float32) / 255.0
        obs[camera] = torch.from_numpy(np.moveaxis(pair, -1, 1))[None].cuda()
    state_pair = state[previous : index + 1] if index else np.repeat(state[:1], 2, axis=0)
    obs["state"] = torch.from_numpy(state_pair[:, :state_dim]).float()[None].cuda()
    return obs, state[index], np.load(path / "action.npy")[index]


def first_block(policy, obs, seed):
    policy.kwargs["generator"].manual_seed(seed)
    with torch.no_grad():
        action = policy.predict_action(obs)["action"][0, 0].cpu().numpy()
        normalized = policy.normalizer.normalize({key: value.clone() for key, value in obs.items()})
        flat = {key: value[:, : policy.n_obs_steps].reshape(-1, *value.shape[2:]) for key, value in normalized.items()}
        features = policy.obs_encoder(flat)
    return action, features.detach().cpu().numpy().reshape(-1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    policy = hydra.utils.instantiate(payload["config"]["official_policy"])
    apply_saved_vision(policy, payload["config"])
    policy.load_state_dict(payload["model"], strict=True)
    policy.cuda().eval()
    policy.kwargs["generator"] = torch.Generator(device="cuda")
    state_dim = int(np.prod(policy.obs_encoder.obs_shapes["state"]))
    selected = windows()
    base_actions = []
    base_features = []
    per_joint = []
    for number, (path, index, phase) in enumerate(selected):
        obs, state, absolute = observation(path, index, state_dim)
        action, features = first_block(policy, obs, 1729 + number)
        base_actions.append(action)
        base_features.append(features)
        pred = action.reshape(6, 8)
        truth = absolute.reshape(6, 8)
        integrated = state[15:22] + np.cumsum(pred[:, :7], axis=0)
        per_joint.append(np.abs(integrated - truth[:, :7]))
    per_joint = np.concatenate(per_joint, axis=0)
    report = dict(
        windows=len(selected),
        joint_mae_deg_by_joint=np.round(np.degrees(per_joint.mean(0)), 3).tolist(),
        cameras={},
    )
    for camera in CAMERAS:
        action_delta = []
        width_delta = []
        feature_ratio = []
        for number, (path, index, phase) in enumerate(selected):
            obs, _, _ = observation(path, index, state_dim)
            obs[camera] = torch.full_like(obs[camera], 0.5)
            action, features = first_block(policy, obs, 1729 + number)
            delta = action.reshape(6, 8) - base_actions[number].reshape(6, 8)
            action_delta.append(np.abs(delta[:, :7]))
            width_delta.append(np.abs(delta[:, 7]))
            base = np.linalg.norm(base_features[number])
            feature_ratio.append(float(np.linalg.norm(features - base_features[number]) / max(base, 1e-8)))
        joints = np.concatenate(action_delta, axis=0)
        report["cameras"][camera] = dict(
            feature_l2_change_ratio=float(np.mean(feature_ratio)),
            joint_command_mae_deg=float(np.degrees(joints.mean())),
            gripper_width_mae_mm=float(np.concatenate(width_delta).mean() * 1000),
        )
        print(camera, report["cameras"][camera], flush=True)
    action_delta = []
    width_delta = []
    for number, (path, index, phase) in enumerate(selected):
        obs, _, _ = observation(path, index, state_dim)
        for camera in CAMERAS:
            obs[camera] = torch.full_like(obs[camera], 0.5)
        action, _ = first_block(policy, obs, 1729 + number)
        delta = action.reshape(6, 8) - base_actions[number].reshape(6, 8)
        action_delta.append(np.abs(delta[:, :7]))
        width_delta.append(np.abs(delta[:, 7]))
    joints = np.concatenate(action_delta, axis=0)
    report["all_cameras_gray"] = dict(
        joint_command_mae_deg=float(np.degrees(joints.mean())),
        gripper_width_mae_mm=float(np.concatenate(width_delta).mean() * 1000),
    )
    print("all_cameras_gray", report["all_cameras_gray"], flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    print("joint_mae_deg_by_joint", report["joint_mae_deg_by_joint"], flush=True)


if __name__ == "__main__":
    main()
