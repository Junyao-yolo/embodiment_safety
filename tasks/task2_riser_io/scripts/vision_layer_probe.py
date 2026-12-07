"""Layer-wise check of whether Task2 images survive the encoder and the UNet."""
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
OUT = ROOT / "outputs/task2_riser_io/reports/baseline_chunk8_diagnosis_v001/vision_layers.json"


def l2(a, b):
    return float(torch.linalg.vector_norm(a.float() - b.float()))


def load_policy(path):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    policy = hydra.utils.instantiate(payload["config"]["official_policy"])
    policy.load_state_dict(payload["model"], strict=True)
    return policy.cuda().eval(), payload


def sample():
    manifest = json.loads((ROOT / "outputs/task2_riser_io/data/opposed_v002/prepared/manifest.json").read_text())
    episode = next(row for row in manifest["episodes"] if row["split"] != "train")
    path = Path(episode["path"])
    phases = json.loads((path / "episode.json").read_text())["phases"]
    grasp = phases.index("grasp")
    approach = phases.index("approach")
    images = {}
    for camera in CAMERAS:
        stack = np.load(path / f"{camera}.npy", mmap_mode="r")
        images[camera] = {
            "grasp": torch.from_numpy(np.moveaxis(stack[grasp].astype(np.float32) / 255.0, -1, 0))[None].cuda(),
            "approach": torch.from_numpy(np.moveaxis(stack[approach].astype(np.float32) / 255.0, -1, 0))[None].cuda(),
        }
    return path, images


def stage_report(policy, images):
    encoder = policy.obs_encoder
    report = {"keys": list(encoder.obs_shapes), "cameras": {}}
    for camera in CAMERAS:
        core = encoder.obs_nets[camera]
        randomizer = encoder.obs_randomizers[camera]
        real = images[camera]["grasp"]
        other = images[camera]["approach"]
        black = torch.zeros_like(real)
        white = torch.ones_like(real)
        variants = {"real": real, "approach": other, "black": black, "white": white}
        prepared = {}
        for name, image in variants.items():
            normalized = policy.normalizer[camera].normalize(image)
            cropped = randomizer.forward_in(normalized) if randomizer is not None else normalized
            backbone = core.backbone(cropped)
            pooled = core.pool(backbone)
            flat = torch.flatten(pooled, start_dim=1)
            linear = core.nets[-1](flat)
            activated = encoder.activation(linear) if encoder.activation is not None else linear
            prepared[name] = dict(cropped=cropped, backbone=backbone, pooled=pooled, linear=linear, activated=activated)
        real_layers = prepared["real"]
        camera_report = {
            "crop_shape": list(real_layers["cropped"].shape[-2:]),
            "backbone_shape": list(real_layers["backbone"].shape[-3:]),
            "activation": type(encoder.activation).__name__ if encoder.activation is not None else None,
            "real_relu_zero_fraction": float((real_layers["activated"] <= 0).float().mean()),
            "real_preactivation_negative_fraction": float((real_layers["linear"] < 0).float().mean()),
            "comparisons": {},
        }
        for name in ("approach", "black", "white"):
            camera_report["comparisons"][name] = {
                stage: l2(real_layers[stage], prepared[name][stage])
                for stage in ("cropped", "backbone", "pooled", "linear", "activated")
            }
        report["cameras"][camera] = camera_report
    # Column energy of FiLM layers: diffusion-step embedding occupies the first 128 inputs.
    image_dims = 64
    state_dims = 23
    step_count = policy.n_obs_steps
    block = image_dims * len(CAMERAS) + state_dims
    image_energy = {camera: 0.0 for camera in CAMERAS}
    state_energy = 0.0
    counted = 0
    for module in policy.model.modules():
        linear = getattr(module, "cond_encoder", None)
        if linear is None:
            continue
        weight = linear[1].weight.detach()
        cond_dim = weight.shape[1]
        obs_weight = weight[:, cond_dim - block * step_count :]
        counted += 1
        for step in range(step_count):
            cursor = step * block
            for camera in CAMERAS:
                image_energy[camera] += float(obs_weight[:, cursor : cursor + image_dims].abs().mean())
                cursor += image_dims
            state_energy += float(obs_weight[:, cursor : cursor + state_dims].abs().mean())
    report["unet_film_mean_abs_weight"] = {
        **image_energy,
        "state": state_energy,
        "blocks": counted,
    }
    return report


def state_profile():
    manifest = json.loads((ROOT / "outputs/task2_riser_io/data/opposed_v002/prepared/manifest.json").read_text())
    groups = {
        "joint_position": (0, 7),
        "joint_velocity": (7, 14),
        "gripper_width": (14, 15),
        "previous_joint_target": (15, 22),
        "previous_gripper_target": (22, 23),
    }
    buckets = {name: [] for name in ("approach", "grasp", "settle")}
    for row in manifest["episodes"]:
        if row["split"] != "train":
            continue
        path = Path(row["path"])
        phases = json.loads((path / "episode.json").read_text())["phases"]
        state = np.load(path / "state.npy")
        for phase, values in buckets.items():
            index = [i for i, name in enumerate(phases) if name == phase]
            if index:
                values.append(state[index])
    profile = {}
    for phase, chunks in buckets.items():
        data = np.concatenate(chunks)
        profile[phase] = {
            name: dict(
                mean=np.round(data[:, start:stop].mean(0), 4).tolist(),
                std=np.round(data[:, start:stop].std(0), 4).tolist(),
            )
            for name, (start, stop) in groups.items()
        }
    grasp = np.concatenate(buckets["grasp"])[:, 14]
    approach = np.concatenate(buckets["approach"])[:, 14]
    profile["gripper_width_mm"] = dict(
        approach_mean=float(approach.mean() * 1000),
        grasp_end_mean=float(grasp[-1] * 1000) if False else float(np.median(grasp) * 1000),
        grasp_min=float(grasp.min() * 1000),
        grasp_max=float(grasp.max() * 1000),
    )
    return profile


def main():
    _, images = sample()
    runs = {
        "crop76_epoch18": ROOT / "outputs/task2_riser_io/runs/official_dp_current_input_v001/checkpoints/best_ema.pt",
        "nocrop128_epoch18": ROOT / "outputs/task2_riser_io/runs/official_dp_nocrop128_epoch100_v001/checkpoints/ema_epoch_0018.pt",
    }
    report = {"state": state_profile(), "models": {}}
    for name, path in runs.items():
        policy, _ = load_policy(path)
        report["models"][name] = stage_report(policy, images)
        del policy
        torch.cuda.empty_cache()
        print(name, json.dumps(report["models"][name]["cameras"]["wrist_left"], indent=2), flush=True)
        print("film", report["models"][name]["unet_film_mean_abs_weight"], flush=True)
    OUT.write_text(json.dumps(report, indent=2))
    print("wrote", OUT, flush=True)


if __name__ == "__main__":
    main()
