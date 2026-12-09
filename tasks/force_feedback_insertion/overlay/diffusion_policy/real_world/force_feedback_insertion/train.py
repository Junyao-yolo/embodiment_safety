"""Train one independently initialized DP version and seed."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import sys


def config_for(dp_root, dataset, output, variant, seed):
    from omegaconf import OmegaConf
    from force_dp.observation import CAMERAS
    OmegaConf.register_new_resolver('eval', eval, replace=True)
    OmegaConf.register_new_resolver('now', lambda fmt: datetime.now().strftime(fmt), replace=True)
    cfg = OmegaConf.load(Path(__file__).parent / 'train_base.yaml')
    del cfg['defaults']
    shapes = {k: dict(shape=[3, 128, 128], type='rgb') for k in CAMERAS}
    shapes['state'] = dict(shape=[14], type='low_dim')
    if variant == 'B':
        shapes['force_history'] = dict(shape=[60], type='low_dim')
    cfg._target_ = 'force_dp.workspace.TrainDiffusionUnetHybridWorkspace'
    cfg.task = dict(name='force_dp_insertion', shape_meta=dict(obs=shapes, action=dict(shape=[7])),
        crop_shape=[112, 112], dataset=dict(_target_='force_dp.dataset.InsertionDataset',
            dataset_path=str(dataset.resolve()), variant=variant, horizon=16, n_obs_steps=2),
        env_runner=dict(_target_='force_dp.runner.OfflineRunner'))
    cfg.n_action_steps = 2
    cfg.policy.down_dims = [256, 512, 1024]
    cfg.training.seed = seed
    cfg.training.num_epochs = 100
    cfg.training.checkpoint_every = 1
    cfg.training.resume = False
    cfg.dataloader.batch_size = cfg.val_dataloader.batch_size = 32
    cfg.dataloader.num_workers = cfg.val_dataloader.num_workers = 2
    cfg.checkpoint.topk = dict(monitor_key='val_loss', mode='min', k=2,
        format_str='epoch={epoch:04d}-val_loss={val_loss:.6f}.ckpt')
    cfg.logging.mode = 'disabled'
    cfg.logging.project = 'force_dp_pilot'
    cfg.exp_name = f'{variant}_seed{seed}'
    cfg.project_root = str(Path(__file__).parent)
    cfg.multi_run.run_dir = str(output)
    cfg.hydra.run.dir = str(output)
    cfg.hydra.sweep.subdir = str(seed)
    return cfg


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dp-root', type=Path,
        default=Path('/mnt/data2/wjy_SERL/Embodied_Safety/third_party/diffusion_policy'))
    p.add_argument('--dataset', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--variant', choices=['A', 'B'], required=True)
    p.add_argument('--seed', choices=[0, 1], type=int, required=True)
    p.add_argument('--config-only', action='store_true')
    args = p.parse_args()
    dependencies = args.dp_root.parents[1] / 'tools/tool_hang_benchmark_v001'
    sys.path[:0] = [str(Path(__file__).parent), str(dependencies / 'official_deps'), str(dependencies / 'deps'), str(args.dp_root)]
    from omegaconf import OmegaConf
    cfg = config_for(args.dp_root, args.dataset, args.output, args.variant, args.seed)
    if args.config_only:
        print(OmegaConf.to_yaml(cfg, resolve=True))
        return
    meta = json.loads((args.dataset / 'manifest.json').read_text())
    if meta['split_counts'] != dict(train=16, val=4):
        raise ValueError('Expected the shared 16/4 split')
    cfg.collection = dict(action_scale=meta['episodes'][0]['action_scale'],
                          compliance=meta['episodes'][0]['compliance'],
                          force_source=meta['force_source'], force_units=meta['force_units'],
                          force_frame=meta['force_frame'], force_tare=meta['force_tare'],
                          settings=meta['episodes'][0]['settings'])
    args.output.mkdir(parents=True, exist_ok=False)
    OmegaConf.save(cfg, args.output / 'config.yaml', resolve=True)
    from force_dp.workspace import TrainDiffusionUnetHybridWorkspace
    workspace = TrainDiffusionUnetHybridWorkspace(cfg, output_dir=str(args.output))
    workspace.run()


if __name__ == '__main__':
    main()
