"""Warm-start the 50-demo checkpoint with a new external camera tower.

The loaded EMA weights initialize both the training model and the EMA copy.
The external ResNet18 and its Linear(64) are then reinitialized on both.
The checkpoint normalizer, including the 33-d state, is kept as loaded.
"""

import os
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from learning.bootstrap import configure

configure()

import hydra
import numpy as np
import torch
from omegaconf import OmegaConf, open_dict

from learning.dataset.task1_observation import CAMERAS, observation

OmegaConf.register_new_resolver("eval", eval, replace=True)

CHECKPOINT = (
    "/mnt/data2/wjy_SERL/Embodied_Safety/outputs/runs/task1/"
    "diffusion_policy/front_camera_train50_v001/checkpoints/latest.ckpt"
)
DATASET = (
    "/mnt/data2/wjy_SERL/Embodied_Safety/outputs/datasets/task1/"
    "front_camera_train100_v001"
)
EXTERNAL_INIT_SEED = 20261128


def reset_external(policy):
    core = policy.obs_encoder.obs_nets["external"]
    backbone = None
    linear = None
    for module in core.modules():
        if module.__class__.__name__ == "ResNet18Conv":
            backbone = module
        if isinstance(module, torch.nn.Linear) and module.out_features == 64:
            linear = module
    if backbone is None or linear is None:
        names = sorted({type(module).__name__ for module in core.modules()})
        raise RuntimeError(
            "External branch is missing ResNet18Conv or Linear(64): " + ", ".join(names)
        )
    for module in backbone.modules():
        reset = getattr(module, "reset_parameters", None)
        if reset is not None:
            reset()
    linear.reset_parameters()


def apply_checkpoint(workspace):
    checkpoint = os.environ.get("TASK1_WARMSTART_CKPT", CHECKPOINT)
    reset_external_branch = os.environ.get("TASK1_WARMSTART_RESET_EXTERNAL", "1") == "1"
    payload = torch.load(checkpoint, map_location="cpu", pickle_module=__import__("dill"), weights_only=False)
    weights = payload["state_dicts"]["ema_model"]
    workspace.model.load_state_dict(weights)
    workspace.ema_model.load_state_dict(weights)
    action = workspace.model.normalizer.params_dict["action"]
    state = workspace.model.normalizer.params_dict["state"]
    print(
        "loaded normalizer",
        "action", tuple(action["scale"].shape),
        "state", tuple(state["scale"].shape),
    )
    state_scale = state["scale"].detach().cpu()
    state_offset = state["offset"].detach().cpu()
    if state_scale.shape != (33,) or state_offset.shape != (33,):
        raise RuntimeError(f"Expected 33-d state normalizer, got {tuple(state_scale.shape)}")
    if not torch.equal(state_scale[22:28], torch.ones(6)) or not torch.equal(state_offset[22:28], torch.zeros(6)):
        raise RuntimeError("Rot6d normalizer slice is not identity")
    print(
        "action scale", action["scale"].detach().cpu().tolist(),
        "action offset", action["offset"].detach().cpu().tolist(),
    )
    if reset_external_branch:
        probe_name, before_probe = next(
            (name, value.detach().clone())
            for name, value in workspace.model.obs_encoder.obs_nets["external"].named_parameters()
        )
        torch.manual_seed(EXTERNAL_INIT_SEED)
        reset_external(workspace.model)
        after_probe = dict(workspace.model.obs_encoder.obs_nets["external"].named_parameters())[probe_name]
        if torch.equal(before_probe, after_probe):
            raise RuntimeError("External reset did not change the branch")
        workspace.ema_model.obs_encoder.obs_nets["external"].load_state_dict(
            workspace.model.obs_encoder.obs_nets["external"].state_dict()
        )
    print("external_reset", reset_external_branch, "checkpoint", checkpoint)
    external, rest = [], []
    for name, param in workspace.model.named_parameters():
        if not param.requires_grad:
            continue
        if "obs_nets.external." in name:
            external.append(param)
        else:
            rest.append(param)
    if not external or not rest:
        raise RuntimeError(f"Parameter groups are empty: external={len(external)} rest={len(rest)}")
    workspace.optimizer = torch.optim.AdamW(
        (
            {"params": external, "lr": 1e-4},
            {"params": rest, "lr": 2e-5},
        ),
        betas=(0.95, 0.999),
        eps=1e-8,
        weight_decay=1e-6,
    )
    workspace.global_step = 0
    workspace.epoch = 0
    torch.manual_seed(workspace.cfg.training.seed)
    np.random.seed(workspace.cfg.training.seed)
    random.seed(workspace.cfg.training.seed)
    print(
        "warm start ready",
        "external_tensors", len(external),
        "other_tensors", len(rest),
        "activation", type(workspace.model.obs_encoder.activation).__name__,
        "ema_step_not_restored", True,
    )
    del payload


def smoke(workspace):
    state = np.zeros((2, 31), dtype=np.float32)
    state[:, 22:26] = np.array([0, 0, 0, 1], dtype=np.float32)
    images = {key: np.zeros((2, 256, 256, 3), dtype=np.uint8) for key in CAMERAS}
    obs = observation(images, state, "current")
    batch = {
        "obs": {key: value[None].to(workspace.model.device) for key, value in obs.items()},
        "action": torch.zeros(1, workspace.model.horizon, 7, device=workspace.model.device),
    }
    workspace.model.train()
    loss = workspace.model.compute_loss(batch)
    loss.backward()
    workspace.optimizer.step()
    workspace.optimizer.zero_grad(set_to_none=True)
    print("smoke_loss", float(loss.detach().cpu()))


@hydra.main(
    version_base=None,
    config_path="config",
    config_name="train_diffusion_unet_hybrid_workspace",
)
def main(cfg):
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = True
    batch_size = int(os.environ.get("TASK1_BATCH_SIZE", "4"))
    workers = int(os.environ.get("TASK1_NUM_WORKERS", "2"))
    with open_dict(cfg):
        cfg.policy.obs_encoder_activation = "leaky_relu_0.01"
        cfg.training.preserve_normalizer = True
        cfg.training.resume = False
        cfg.training.bf16 = os.environ.get("TASK1_BF16", "0") == "1"
        cfg.training.num_epochs = int(os.environ.get("TASK1_NUM_EPOCHS", "20"))
        cfg.training.checkpoint_every = 5
        cfg.training.lr_warmup_steps = int(os.environ.get("TASK1_WARMUP_STEPS", "1000"))
        cfg.training.gradient_accumulate_every = 1
        cfg.training.rollout_every = 1000
        cfg.training.sample_every = 5
        cfg.task.env_runner.n_test = 0
        cfg.task.dataset.dataset_path = DATASET
        cfg.task.dataset.train_stride = int(os.environ.get("TASK1_TRAIN_STRIDE", "1"))
        cfg.dataloader.batch_size = batch_size
        cfg.dataloader.num_workers = workers
        cfg.dataloader.pin_memory = True
        cfg.dataloader.persistent_workers = workers > 0
        cfg.val_dataloader.batch_size = batch_size
        cfg.val_dataloader.num_workers = min(2, workers)
        cfg.val_dataloader.pin_memory = True
        cfg.val_dataloader.persistent_workers = workers > 0
        cfg.checkpoint.topk.monitor_key = "val_loss"
        cfg.checkpoint.topk.mode = "min"
        cfg.checkpoint.topk.k = 3
        cfg.checkpoint.topk.format_str = "epoch={epoch:04d}-val_loss={val_loss:.6f}.ckpt"
    workspace = hydra.utils.get_class(cfg._target_)(cfg)
    apply_checkpoint(workspace)
    if os.environ.get("TASK1_WARMSTART_SMOKE") == "1":
        device = torch.device(cfg.training.device)
        workspace.model.to(device)
        smoke(workspace)
        return
    workspace.run()
    if workspace._saving_thread is not None:
        workspace._saving_thread.join()
    workspace.save_checkpoint(use_thread=False)


if __name__ == "__main__":
    main()
