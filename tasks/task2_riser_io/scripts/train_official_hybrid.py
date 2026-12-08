"""Train the Task2 official Hybrid policy from the saved run configuration.

The original tools/task2_official_dp_v001/train.py is not in the tree. This
follows the hyperparameters recorded in that run: 2553 updates per epoch,
AdamW, EMA power 0.75, FP32, and epsilon-MSE validation of the EMA.
"""
import argparse
import copy
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path("/mnt/data2/wjy_SERL/Embodied_Safety")
sys.path.insert(0, str(ROOT))
from learning.bootstrap import configure

configure()
import hydra
from diffusion_policy.model.diffusion.ema_model import EMAModel
from learning.controller.task2_vision import install_layer3_encoder
from learning.dataset.task2_image_dataset import Task2ImageDataset

PREPARED = ROOT / "outputs/task2_riser_io/data/opposed_v002/prepared"
BASE_CONFIG = ROOT / "outputs/task2_riser_io/runs/official_dp_current_input_v001/config.json"


def cuda_batch(batch):
    return {
        "action": batch["action"].cuda(non_blocking=True),
        "obs": {key: value.cuda(non_blocking=True) for key, value in batch["obs"].items()},
    }


def save_payload(path, cfg, model, ema_model, opt, sched, step, epoch, best, train_seconds, ema):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(
        config=cfg,
        model=model.state_dict(),
        ema=ema_model.state_dict(),
        optimizer=opt.state_dict(),
        scheduler=sched.state_dict(),
        step=step,
        epoch=epoch,
        best_val_epsilon_mse=best,
        train_seconds=train_seconds,
        ema_optimization_step=ema.optimization_step,
        torch_rng=torch.get_rng_state(),
        cuda_rng=torch.cuda.get_rng_state(),
        numpy_rng=np.random.get_state(),
        python_rng=random.getstate(),
    )
    temporary = path.with_suffix(".partial")
    torch.save(payload, temporary)
    temporary.replace(path)


def save_eval_ema(path, cfg, ema_model, step, epoch, val_loss):
    payload = dict(
        config=cfg,
        model=ema_model.state_dict(),
        step=step,
        epoch=epoch,
        ema_val_epsilon_mse=val_loss,
    )
    temporary = path.with_suffix(".partial")
    torch.save(payload, temporary)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, required=True)
    parser.add_argument("--crop", choices=("76", "112", "none"), required=True)
    parser.add_argument("--variant", choices=("official", "state15_layer3"), default="official")
    parser.add_argument("--prepared", type=Path, default=PREPARED)
    parser.add_argument("--keep-epochs", type=int, nargs="*", default=())
    args = parser.parse_args()
    if args.variant == "state15_layer3" and args.crop != "112":
        raise RuntimeError("state15_layer3 uses the 112 crop")
    if args.variant == "official" and args.crop == "112":
        raise RuntimeError("The 112 crop belongs to state15_layer3")
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    source = json.loads(BASE_CONFIG.read_text())
    policy_cfg = copy.deepcopy(source["official_policy"])
    if args.variant == "state15_layer3":
        policy_cfg["shape_meta"]["obs"]["state"]["shape"] = [15]
        policy_cfg["crop_shape"] = [112, 112]
        policy_cfg["obs_encoder_activation"] = "leaky_relu_0.01"
        policy_cfg["obs_encoder_group_norm"] = False
    elif args.crop == "76":
        policy_cfg["crop_shape"] = [76, 76]
    else:
        policy_cfg["crop_shape"] = None
    prepared = args.prepared.resolve()
    dataset = Task2ImageDataset(
        prepared,
        horizon=16,
        n_obs_steps=2,
        pad_before=1,
        pad_after=7,
        drop_previous_targets=args.variant == "state15_layer3",
        joint_noise_std=0.01 if args.variant == "state15_layer3" else 0.0,
    )
    train_batches = math.ceil(len(dataset) / source["batch_size"])
    official_steps = int(source["steps_per_epoch"])
    if prepared == PREPARED.resolve() and train_batches != official_steps:
        raise RuntimeError(f"Expected {official_steps} train batches, found {train_batches}")
    steps_per_epoch = train_batches
    updates = steps_per_epoch * args.epochs
    cfg = dict(source)
    cfg.update(
        output_dir=str(output),
        epochs=args.epochs,
        updates=updates,
        scheduler_total_steps=updates,
        official_policy=policy_cfg,
        crop=args.crop,
        variant=args.variant,
        vision_variant="layer3_imagenet_frozen_bn" if args.variant == "state15_layer3" else None,
        state_fields=(
            ["joint_position[7]", "joint_velocity[7]", "gripper_width[1]"]
            if args.variant == "state15_layer3"
            else ["joint_position[7]", "joint_velocity[7]", "gripper_width[1]", "previous_joint_target[7]", "previous_gripper_target[1]"]
        ),
        joint_position_noise_std_rad=0.01 if args.variant == "state15_layer3" else 0.0,
        changed_variable="state15_layer3_crop112" if args.variant == "state15_layer3" else ("crop_shape" if args.crop == "none" else "epoch_budget"),
        prepared_dir=str(prepared),
        steps_per_epoch=steps_per_epoch,
    )
    (output / "config.json").write_text(json.dumps(cfg, indent=2))
    torch.set_num_threads(4)
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    random.seed(cfg["seed"])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = True
    validation = dataset.get_validation_dataset()
    loader_kwargs = dict(
        batch_size=cfg["batch_size"],
        num_workers=cfg["num_workers"],
        pin_memory=True,
        persistent_workers=False,
        prefetch_factor=2,
    )
    model = hydra.utils.instantiate(policy_cfg)
    if args.variant == "state15_layer3":
        install_layer3_encoder(model)
    model.set_normalizer(dataset.get_normalizer())
    model.cuda()
    ema_model = copy.deepcopy(model)
    ema = EMAModel(
        ema_model,
        update_after_step=cfg["ema"]["update_after_step"],
        inv_gamma=cfg["ema"]["inv_gamma"],
        power=cfg["ema"]["power"],
        min_value=cfg["ema"]["min_value"],
        max_value=cfg["ema"]["max_value"],
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["lr"],
        betas=tuple(cfg["optimizer"]["betas"]),
        eps=cfg["optimizer"]["eps"],
        weight_decay=cfg["optimizer"]["weight_decay"],
    )

    def lr_factor(step):
        if step < cfg["warmup_steps"]:
            return step / max(1, cfg["warmup_steps"])
        span = cfg["scheduler_total_steps"] - cfg["warmup_steps"]
        fraction = (step - cfg["warmup_steps"]) / span
        return 0.5 * (1 + math.cos(math.pi * min(fraction, 1)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    checkpoints = output / "checkpoints"
    checkpoints.mkdir(exist_ok=True)
    step = 0
    epoch = 0
    best = float("inf")
    train_seconds = 0.0
    last = checkpoints / "last.pt"
    if last.exists():
        payload = torch.load(last, map_location="cpu", weights_only=False)
        if (
            payload["config"]["updates"] != updates
            or payload["config"]["crop"] != args.crop
            or payload["config"].get("variant", "official") != args.variant
        ):
            raise RuntimeError("Existing last.pt belongs to a different run")
        model.load_state_dict(payload["model"])
        ema_model.load_state_dict(payload["ema"])
        model.cuda()
        ema_model.cuda()
        optimizer.load_state_dict(payload["optimizer"])
        scheduler.load_state_dict(payload["scheduler"])
        step = payload["step"]
        epoch = payload["epoch"]
        best = payload["best_val_epsilon_mse"]
        train_seconds = payload["train_seconds"]
        ema.optimization_step = payload["ema_optimization_step"]
        torch.set_rng_state(payload["torch_rng"])
        torch.cuda.set_rng_state(payload["cuda_rng"])
        np.random.set_state(payload["numpy_rng"])
        random.setstate(payload["python_rng"])
        del payload
    log = (output / "metrics.jsonl").open("a", buffering=1)

    def record(row):
        log.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)

    def validate():
        ema_model.eval()
        total = 0.0
        count = 0
        generator = torch.Generator().manual_seed(1729)
        loader = DataLoader(validation, shuffle=False, generator=generator, **loader_kwargs)
        with torch.no_grad():
            for batch in loader:
                batch = cuda_batch(batch)
                loss = ema_model.compute_loss(batch)
                count += len(batch["action"])
                total += float(loss) * len(batch["action"])
        ema_model.train()
        return total / count

    while step < updates:
        generator = torch.Generator().manual_seed(cfg["seed"] + epoch)
        order = torch.randperm(len(dataset), generator=generator).tolist()
        consumed = step - epoch * steps_per_epoch
        loader = DataLoader(
            dataset,
            sampler=order[consumed * cfg["batch_size"] :],
            generator=torch.Generator().manual_seed(cfg["seed"] + epoch),
            **loader_kwargs,
        )
        produced = 0
        for batch in loader:
            begin = time.monotonic()
            batch = cuda_batch(batch)
            loss = model.compute_loss(batch)
            loss.backward()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            ema.step(model)
            value = float(loss)
            if not math.isfinite(value):
                raise RuntimeError(f"Nonfinite loss at step {step + 1}")
            torch.cuda.synchronize()
            train_seconds += time.monotonic() - begin
            step += 1
            produced += 1
            if step % 100 == 0:
                record(dict(event="train", step=step, epoch=step / steps_per_epoch, loss=value, lr=scheduler.get_last_lr()[0], train_seconds=train_seconds))
            if step % steps_per_epoch == 0:
                val_loss = validate()
                finished_epoch = step // steps_per_epoch
                record(dict(event="validation", step=step, epoch=finished_epoch, ema_val_epsilon_mse=val_loss))
                if val_loss < best:
                    best = val_loss
                    save_eval_ema(checkpoints / "best_ema.pt", cfg, ema_model, step, finished_epoch, val_loss)
                if finished_epoch in args.keep_epochs or finished_epoch == args.epochs:
                    save_eval_ema(
                        checkpoints / f"ema_epoch_{finished_epoch:04d}.pt",
                        cfg,
                        ema_model,
                        step,
                        finished_epoch,
                        val_loss,
                    )
                save_payload(last, cfg, model, ema_model, optimizer, sched=scheduler, step=step, epoch=finished_epoch, best=best, train_seconds=train_seconds, ema=ema)
                break
        if produced == 0:
            raise RuntimeError("Training epoch produced no batches")
        epoch = step // steps_per_epoch
    record(dict(event="complete", step=step, epoch=args.epochs, best_val_epsilon_mse=best, train_seconds=train_seconds))
    (output / "completed.json").write_text(json.dumps(dict(step=step, epoch=args.epochs, best_val_epsilon_mse=best, train_seconds=train_seconds), indent=2))
    log.close()


if __name__ == "__main__":
    main()
