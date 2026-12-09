"""Prepare the completed 16/4 batch and train independent DP variants sequentially."""
import json
import os
from pathlib import Path
import subprocess
import time

RUN = Path(__file__).resolve().parent
TASK = RUN.parent
PYTHON = '/mnt/data2/wjy_SERL/Embodied_Safety/algos/diffusion_policy/.venv/bin/python'


def main():
    print('Waiting for 16 training and 4 validation demonstrations with completed return checks.', flush=True)
    while True:
        manifest = RUN/'data/batch.json'
        try:
            complete = json.loads(manifest.read_text())['counts'] == dict(train=16, val=4)
        except (FileNotFoundError, json.JSONDecodeError):
            complete = False
        if complete:
            break
        time.sleep(5)
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES='0', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
               OPENBLAS_NUM_THREADS='1', WANDB_MODE='disabled')
    subprocess.run(['docker', 'exec', 'zbr_franka', '/home/cxl/miniconda3/envs/hilserl/bin/python', str(TASK/'kunwei_session.py'), 'prepare', '--run-dir', str(RUN)],
                   check=True, env=env)
    (RUN/'logs').mkdir(exist_ok=True)
    for variant, seed in [('B', 0), ('A', 0), ('B', 1), ('A', 1)]:
        while True:
            free = int(subprocess.check_output(['nvidia-smi', '--query-gpu=memory.free',
                      '--format=csv,noheader,nounits', '--id=0'], text=True).strip())
            if free >= 10000:
                break
            print(f'Waiting for 10000 MiB GPU memory; currently {free} MiB free.', flush=True)
            time.sleep(30)
        name = f'{variant}_seed{seed}'
        print(f'Starting {name}', flush=True)
        with (RUN/'logs'/f'{name}.log').open('x') as log:
            subprocess.run([PYTHON, '-u', str(TASK/'train.py'), '--dataset', str(RUN/'prepared'),
                            '--variant', variant, '--seed', str(seed), '--output', str(RUN/'runs'/name)],
                           stdout=log, stderr=subprocess.STDOUT, check=True, env=env, cwd=TASK)
        print(f'Completed {name}', flush=True)


if __name__ == '__main__':
    main()
