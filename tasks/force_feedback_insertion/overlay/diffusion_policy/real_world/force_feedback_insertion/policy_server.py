"""Serve a frozen original-DP checkpoint to the existing Franka environment."""
import argparse
from pathlib import Path
import socket
import sys
import time


def load_checkpoint(checkpoint, device):
    import dill
    import hydra
    import torch
    from omegaconf import OmegaConf
    OmegaConf.register_new_resolver('eval', eval, replace=True)
    with checkpoint.open('rb') as f:
        payload = torch.load(f, map_location='cpu', pickle_module=dill)
    cfg = payload['cfg']
    model = hydra.utils.instantiate(cfg.policy)
    weights = 'ema_model' if cfg.training.use_ema else 'model'
    model.load_state_dict(payload['state_dicts'][weights])
    model.eval().to(device)
    meta = dict(variant=cfg.task.dataset.variant, training_seed=int(cfg.training.seed),
                checkpoint=str(checkpoint.resolve()), weights=weights,
                n_obs_steps=int(cfg.n_obs_steps), n_action_steps=int(cfg.n_action_steps),
                collection=OmegaConf.to_container(cfg.collection, resolve=True))
    return model, meta


def serve_connection(conn, model, meta, device):
    import numpy as np
    import torch
    from force_dp.ipc import send, receive
    try:
        send(conn, meta)
        while True:
            request = receive(conn)
            if request['command'] == 'reset':
                torch.manual_seed(int(request['rollout_seed']))
                send(conn, dict(ok=True))
                continue
            if request['command'] != 'action':
                raise ValueError('Unknown policy command')
            frames = request['observations']
            if len(frames) != meta['n_obs_steps']:
                raise ValueError('Expected the complete control-step observation history')
            batch = {k: torch.from_numpy(np.stack([x[k] for x in frames])[None]).to(device)
                     for k in frames[-1]}
            started = time.monotonic()
            with torch.no_grad():
                action = model.predict_action(batch)['action'][0].detach().cpu().numpy()
            send(conn, dict(action=action, inference_s=time.monotonic()-started))
    except (EOFError, ConnectionError):
        return
    except Exception as exc:
        try:
            send(conn, dict(error=str(exc)))
        except ConnectionError:
            pass


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--socket', type=Path, required=True)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--dp-root', type=Path,
        default=Path('/mnt/data2/wjy_SERL/Embodied_Safety/third_party/diffusion_policy'))
    args = p.parse_args()
    dependencies = args.dp_root.parents[1] / 'tools/tool_hang_benchmark_v001'
    sys.path[:0] = [str(Path(__file__).parent), str(dependencies/'official_deps'),
                   str(dependencies/'deps'), str(args.dp_root)]
    import torch
    torch.set_num_threads(4)
    model, meta = load_checkpoint(args.checkpoint, args.device)
    args.socket.parent.mkdir(parents=True, exist_ok=True)
    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    listener.bind(str(args.socket))
    try:
        listener.listen(1)
        print('POLICY_READY', meta, 'socket=', args.socket, flush=True)
        while True:
            conn, _ = listener.accept()
            with conn:
                serve_connection(conn, model, meta, args.device)
    finally:
        listener.close()
        args.socket.unlink(missing_ok=True)


if __name__ == '__main__':
    main()
