"""Compare DP sampling speed and action error on held-out demonstrations."""
import argparse
import json
from pathlib import Path
import sys
import time


def validation_windows(dataset, n_obs_steps, n_action_steps, samples_per_episode):
    import numpy as np
    metadata = json.loads((dataset / 'manifest.json').read_text())
    windows = []
    actions = np.load(dataset / 'action.npy', mmap_mode='r')
    for episode in metadata['episodes']:
        if episode['split'] != 'val':
            continue
        rows = episode['rows']
        last = rows - n_action_steps
        if last < 0:
            raise ValueError('Validation episode is shorter than the action horizon')
        uniform = np.unique(np.linspace(0, last, samples_per_episode, dtype=int))
        events = np.flatnonzero(np.abs(actions[episode['offset']:episode['offset'] + rows, 6]) >= .5)
        anchors = np.unique(np.concatenate([uniform, events[events <= last]]))
        for anchor in anchors:
            obs_rows = np.maximum(0, np.arange(anchor - n_obs_steps + 1, anchor + 1))
            windows.append(dict(episode=episode['path'], anchor=int(anchor),
                selection='uniform' if anchor in uniform else 'gripper_event',
                obs_rows=(obs_rows + episode['offset']).tolist(),
                action_rows=list(range(episode['offset'] + int(anchor),
                                       episode['offset'] + int(anchor) + n_action_steps))))
    if not windows:
        raise ValueError('No validation trajectories')
    return metadata, windows


def load_arrays(dataset, variant, cameras):
    import numpy as np
    keys = [*cameras, 'state', 'action']
    if variant == 'B':
        keys.append('force_history')
    return {key: np.load(dataset / (key + '.npy'), mmap_mode='r') for key in keys}


def observation_batch(arrays, cameras, window):
    import numpy as np
    import torch
    batch = {}
    for key, array in arrays.items():
        if key == 'action':
            continue
        values = array[window['obs_rows']].astype(np.float32)
        if key in cameras:
            values = values.transpose(0, 3, 1, 2) / 255.
        batch[key] = torch.from_numpy(values.copy())[None]
    return batch


def summarize(records):
    import numpy as np
    elapsed = np.array([row['inference_s'] for row in records])
    delta = np.concatenate([row['translation_command_error_mm'] for row in records], axis=0)
    normalized = np.concatenate([row['normalized_action_error'] for row in records], axis=0)
    confusion = np.zeros((3, 3), dtype=int)
    for row in records:
        for truth, predicted in zip(row['gripper_target_class'], row['gripper_prediction_class']):
            confusion[truth + 1, predicted + 1] += 1
    return dict(samples=len(records), inference_p50_s=float(np.median(elapsed)),
        inference_p95_s=float(np.percentile(elapsed, 95)), inference_max_s=float(elapsed.max()),
        translation_command_mae_mm=np.abs(delta).mean(axis=0).tolist(),
        translation_command_rmse_mm=np.sqrt((delta ** 2).mean(axis=0)).tolist(),
        normalized_action_mse_per_dimension=(normalized ** 2).mean(axis=0).tolist(),
        gripper_class_order=[-1, 0, 1], gripper_confusion_truth_rows=confusion.tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--samples-per-episode', type=int, default=6)
    parser.add_argument('--seeds', type=int, nargs='+', default=[0, 1])
    parser.add_argument('--candidates', nargs='+', help='Configurations as horizon:DDPM|DDIM:steps')
    parser.add_argument('--dp-root', type=Path,
        default=Path('/mnt/data2/wjy_SERL/Embodied_Safety/third_party/diffusion_policy'))
    args = parser.parse_args()
    if args.samples_per_episode < 1:
        parser.error('--samples-per-episode must be positive')
    dependencies = args.dp_root.parents[1] / 'tools/tool_hang_benchmark_v001'
    sys.path[:0] = [str(Path(__file__).parent), str(dependencies / 'official_deps'),
                   str(dependencies / 'deps'), str(args.dp_root)]
    import numpy as np
    import torch
    from diffusers.schedulers.scheduling_ddim import DDIMScheduler
    from diffusers.schedulers.scheduling_ddpm import DDPMScheduler
    from policy_server import load_checkpoint
    torch.set_num_threads(4)
    model, policy = load_checkpoint(args.checkpoint, args.device)
    metadata, windows = validation_windows(args.dataset, policy['n_obs_steps'],
        policy['n_action_steps'], args.samples_per_episode)
    arrays = load_arrays(args.dataset, policy['variant'], metadata['cameras'])
    scheduler_config = model.noise_scheduler.config
    baseline_steps = model.num_inference_steps
    baseline_horizon = int(model.horizon)
    candidates = [(baseline_horizon, 'DDPM', baseline_steps), (8, 'DDPM', baseline_steps),
                  (baseline_horizon, 'DDIM', 20), (8, 'DDIM', 20)]
    if args.candidates:
        candidates = []
        for value in args.candidates:
            horizon, name, steps = value.split(':')
            horizon, steps = int(horizon), int(steps)
            if name not in ('DDPM', 'DDIM') or not 1 <= steps <= scheduler_config.num_train_timesteps:
                parser.error(f'Invalid sampling configuration: {value}')
            if horizon < policy['n_obs_steps'] + policy['n_action_steps'] - 1:
                parser.error(f'Horizon cannot contain the requested action slice: {value}')
            candidates.append((horizon, name, steps))
    device = torch.device(args.device)

    def synchronize():
        if device.type == 'cuda':
            torch.cuda.synchronize(device)

    result = dict(checkpoint=policy, dataset=str(args.dataset.resolve()),
        data_split='val', window_selection='uniform anchors plus gripper-command events',
        action_period_reference_s=metadata['decision_period_median_s'],
        device=str(device), torch_version=torch.__version__,
        device_name=torch.cuda.get_device_name(device) if device.type == 'cuda' else 'cpu',
        measurement='Wall time for tensor transfer, predict_action, and action copy to CPU; excludes cameras, RPC and robot execution.',
        interpretation='Offline action error is not insertion success. Select deployment settings using separate development trials.',
        action_scale=policy['collection']['action_scale'], candidates=[])
    scale = float(policy['collection']['action_scale'][0])
    for horizon, name, steps in candidates:
        model.horizon = horizon
        scheduler_cls = DDPMScheduler if name == 'DDPM' else DDIMScheduler
        model.noise_scheduler = scheduler_cls.from_config(scheduler_config)
        model.num_inference_steps = steps
        warm = observation_batch(arrays, metadata['cameras'], windows[0])
        with torch.inference_mode():
            torch.manual_seed(args.seeds[0])
            model.predict_action({key: value.to(device) for key, value in warm.items()})
        synchronize()
        records = []
        for window in windows:
            cpu_batch = observation_batch(arrays, metadata['cameras'], window)
            target_np = arrays['action'][window['action_rows']].astype(np.float32)
            for seed in args.seeds:
                torch.manual_seed(seed)
                synchronize()
                started = time.perf_counter()
                with torch.inference_mode():
                    prediction_device = model.predict_action(
                        {key: value.to(device) for key, value in cpu_batch.items()})['action']
                    prediction = prediction_device[0].detach().cpu().numpy()
                synchronize()
                elapsed = time.perf_counter() - started
                if not np.isfinite(prediction).all():
                    raise ValueError(f'Nonfinite prediction for {name}-{steps}')
                if prediction.shape != target_np.shape:
                    raise ValueError(f'Action shape mismatch: {prediction.shape} vs {target_np.shape}')
                with torch.inference_mode():
                    target = torch.from_numpy(target_np[None]).to(device)
                    normalized_delta = (model.normalizer['action'].normalize(prediction_device) -
                                        model.normalizer['action'].normalize(target))[0].cpu().numpy()
                classes = lambda x: np.where(x <= -.5, -1, np.where(x >= .5, 1, 0)).tolist()
                records.append(dict(episode=window['episode'], anchor=window['anchor'],
                    selection=window['selection'], seed=seed,
                    inference_s=elapsed,
                    translation_command_error_mm=((np.clip(prediction[:, :3], -1., 1.) -
                                                   target_np[:, :3]) * scale * 1000).tolist(),
                    normalized_action_error=normalized_delta.tolist(),
                    gripper_target_class=classes(target_np[:, 6]),
                    gripper_prediction_class=classes(prediction[:, 6])))
        row = dict(horizon=horizon, n_action_steps=policy['n_action_steps'], scheduler=name,
                   inference_steps=steps, summary=summarize(records), records=records)
        result['candidates'].append(row)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + '\n')
        print(json.dumps({key: value for key, value in row.items() if key != 'records'}), flush=True)


if __name__ == '__main__':
    main()
