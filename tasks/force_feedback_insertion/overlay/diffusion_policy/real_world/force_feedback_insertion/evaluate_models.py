"""Run the four frozen insertion policies sequentially with operator trial gates."""
import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

from evaluate5 import finished_session
from force_dp.ipc import receive

TASK = Path(__file__).resolve().parent
DP_PYTHON = Path('/mnt/data2/wjy_SERL/Embodied_Safety/algos/diffusion_policy/.venv/bin/python')


def completed_trials(root):
    count = 0
    for index in range(1, 21):
        result = finished_session(root, index)
        if result is None:
            continue
        _, metadata = result
        if metadata['status'] != 'completed':
            raise RuntimeError(f'Trial {index} needs review before resuming: {metadata["status"]}')
        if 'success_grade' in metadata and 'operator_stage' in metadata:
            count += 1
    return count


def policy_metadata(path):
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
        connection.settimeout(3)
        connection.connect(str(path))
        return receive(connection)


def evaluation_command(run_dir, name, checkpoint, policy_socket, evaluation_root, configuration_prefix):
    return ['docker', 'exec', '-it', '-e', 'DISPLAY=:1',
        '-e', 'XAUTHORITY=/tmp/ns_reward_manual.xauth', '-e', 'JAX_PLATFORMS=cpu',
        'zbr_franka', 'bash', str(TASK / 'run.sh'), 'evaluate5',
        '--start', str(run_dir / 'start.json'), '--settings', str(run_dir / 'settings.json'),
        '--checkpoint', str(checkpoint), '--socket', str(policy_socket),
        '--phase', 'test', '--configuration-prefix', configuration_prefix,
        '--rollout-seed-start', '0', '--trials', '20', '--batch-size', '20',
        '--model-trials', '20', '--trial-offset', '0',
        '--output-root', str(evaluation_root / name / 'block01')]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--models', nargs='+', help='Run only these frozen models, in order')
    parser.add_argument('--evaluation-root', type=Path)
    parser.add_argument('--manifest', type=Path)
    parser.add_argument('--configuration-prefix', default='normal_round01')
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    evaluation_root = (args.evaluation_root or run_dir / 'evaluation/normal20').resolve()
    manifest_path = args.manifest or run_dir / 'evaluation/normal20_frozen_models.json'
    manifest = json.loads(manifest_path.read_text())
    order = args.models or manifest['test_order']
    paused = set(manifest.get('paused_models', []))
    for name in order:
        if name not in manifest['models']:
            parser.error(f'Unknown frozen model: {name}')
        if args.models and name in paused:
            parser.error(f'{name} is paused; resume it in the experiment plan before launching')
    order = [name for name in order if name not in paused]
    for name in order:
        path = Path(manifest['models'][name]['checkpoint'])
        if not path.is_file():
            raise FileNotFoundError(path)
    print('每个模型 20 条；原始 DDPM 100 次去噪，长度 16，执行 2 步。', flush=True)
    print('顺序：' + ' → '.join(order), flush=True)
    for name in order:
        checkpoint = Path(manifest['models'][name]['checkpoint']).resolve()
        root = evaluation_root / name / 'block01'
        count = completed_trials(root)
        if count == 20:
            print(f'{name} 已完成 20/20，保留结果。', flush=True)
            continue
        print(f'当前模型 {name}：已有 {count}/20 条，继续下一未完成条目。', flush=True)
        service = None
        service_log = None
        owned_socket = None
        try:
            reused = False
            policy_socket = Path('/mnt/data2/wjy_SERL/dp_kw_B0.sock')
            if name == 'B_seed0' and policy_socket.exists():
                try:
                    metadata = policy_metadata(policy_socket)
                    reused = True
                except (ConnectionError, FileNotFoundError, TimeoutError, EOFError):
                    reused = False
            if not reused:
                policy_socket = Path(f'/mnt/data2/wjy_SERL/dp_eval_{name}_{os.getpid()}.sock')
                owned_socket = policy_socket
                service_log = (run_dir / 'logs' / f'policy_{name}_normal20.log').open('a')
                service = subprocess.Popen([str(DP_PYTHON), '-u', str(TASK / 'policy_server.py'),
                    '--checkpoint', str(checkpoint), '--socket', str(policy_socket),
                    '--device', 'cuda:0'], stdout=service_log, stderr=subprocess.STDOUT,
                    start_new_session=True)
                deadline = time.monotonic() + 180
                while True:
                    if service.poll() is not None:
                        raise RuntimeError(f'{name} policy server exited; see its log')
                    if time.monotonic() > deadline:
                        raise TimeoutError(f'{name} policy server did not become ready')
                    try:
                        metadata = policy_metadata(policy_socket)
                        break
                    except (ConnectionError, FileNotFoundError, TimeoutError, EOFError):
                        time.sleep(.25)
            if Path(metadata['checkpoint']).resolve() != checkpoint:
                raise RuntimeError(f'{name}: policy server loaded a different checkpoint')
            if metadata['variant'] != name.split('_')[0] or metadata['training_seed'] != int(name[-1]):
                raise RuntimeError(f'{name}: policy variant or training seed mismatch')
            print(f'{name} 权重已加载：{checkpoint.name}；请按终端提示确认回位。', flush=True)
            child = subprocess.Popen(evaluation_command(run_dir, name, checkpoint, policy_socket, evaluation_root, args.configuration_prefix))
            try:
                code = child.wait()
            except KeyboardInterrupt:
                print('等待当前测试保存并关闭设备；请勿重复按 Ctrl+C。', flush=True)
                child.wait()
                return 130
            if code:
                print(f'{name} 已暂停，退出码 {code}；已有记录保留，重启此入口可继续。', flush=True)
                return code
            if completed_trials(root) != 20:
                raise RuntimeError(f'{name} did not finish 20 assessed trials')
            print(f'{name} 已完成 20/20。', flush=True)
        finally:
            if service is not None and service.poll() is None:
                service.terminate()
                try:
                    service.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    service.kill()
                    service.wait()
            if service_log is not None:
                service_log.close()
            if owned_socket is not None:
                owned_socket.unlink(missing_ok=True)
    print('本次队列已完成：' + '、'.join(order) + '（每个模型 20 条）。', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
