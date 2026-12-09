"""Check A/B input isolation and episode sampling using synthetic data only."""
import argparse
import gc
import json
from pathlib import Path
import sys
import tempfile


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dp-root', type=Path, default=Path('/mnt/data2/wjy_SERL/Embodied_Safety/third_party/diffusion_policy'))
    p.add_argument('--model', action='store_true', help='Run one loss forward pass per original DP variant')
    p.add_argument('--checkpoint-io', action='store_true')
    args = p.parse_args()
    dependencies = args.dp_root.parents[1] / 'tools/tool_hang_benchmark_v001'
    sys.path[:0] = [str(Path(__file__).parent), str(dependencies / 'official_deps'), str(dependencies / 'deps'), str(args.dp_root)]
    import numpy as np
    import torch
    from force_dp.observation import CAMERAS, state_vector
    from force_dp.dataset import InsertionDataset
    from train import config_for
    torch.set_num_threads(2)
    state = dict(tcp_pose=np.arange(7), tcp_vel=np.arange(6), gripper_pose=[.5],
                 tcp_force=[999]*3, tcp_torque=[888]*3, q=[777]*7)
    assert state_vector(state).shape == (14,)
    assert max(state_vector(state)) == 6
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        episodes = [dict(offset=0, rows=20, split='train'), dict(offset=20, rows=20, split='val')]
        (root / 'manifest.json').write_text(json.dumps(dict(episodes=episodes)))
        for key, shape in dict(state=(14,), action=(7,), force_history=(60,),
                              **{k: (128, 128, 3) for k in CAMERAS}).items():
            arr = np.ones((40, *shape), dtype=np.uint8 if key in CAMERAS else np.float32)
            arr[20:] = 100
            np.save(root / (key + '.npy'), arr)
        datasets = [InsertionDataset(root, v) for v in ('A', 'B')]
        assert len(datasets[0]) == len(datasets[1])
        for variant, dataset in zip(('A', 'B'), datasets):
            batch = dataset[0]
            assert ('force_history' in batch['obs']) == (variant == 'B')
            assert batch['obs']['state'].shape == (2, 14)
            for index in range(len(dataset)):
                assert torch.all(dataset[index]['action'] == 1)
            val = dataset.get_validation_dataset()
            for index in range(len(val)):
                assert torch.all(val[index]['action'] == 100)
            norm = dataset.get_normalizer()
            assert float(norm['state'].get_input_stats()['max'].max()) == 1
            cfg = config_for(args.dp_root, root, root / variant, variant, 0)
            if args.model or args.checkpoint_io:
                import hydra
                from force_dp.workspace import TrainDiffusionUnetHybridWorkspace
                model = hydra.utils.instantiate(cfg.policy)
                model.set_normalizer(norm)
                model.eval()
                tensors = dict(obs={k: v.unsqueeze(0) for k, v in batch['obs'].items()},
                               action=batch['action'].unsqueeze(0))
                with torch.no_grad():
                    loss = model.compute_loss(tensors)
                assert torch.isfinite(loss), loss
                print(variant, 'loss forward OK', float(loss))
                if args.checkpoint_io and variant == 'A':
                    import dill
                    from policy_server import load_checkpoint
                    cfg.policy.num_inference_steps = 1
                    cfg.collection = dict(action_scale=[.025, 0, 1], compliance={},
                                          force_source='franka.K_F_ext_hat_K')
                    checkpoint = root/'roundtrip.ckpt'
                    torch.save(dict(cfg=cfg, state_dicts={'ema_model': model.state_dict()}),
                               checkpoint, pickle_module=dill)
                    loaded, metadata = load_checkpoint(checkpoint, 'cpu')
                    with torch.no_grad():
                        prediction = loaded.predict_action(tensors['obs'])['action']
                    assert prediction.shape == (1, 2, 7)
                    assert torch.isfinite(prediction).all()
                    assert metadata['variant'] == 'A' and metadata['weights'] == 'ema_model'
                    print('Checkpoint roundtrip and action prediction OK')
                    del loaded
                    checkpoint.unlink()
                del model
                gc.collect()
            print(variant, 'input isolation, episode boundary, train-only normalization OK')


if __name__ == '__main__':
    main()
