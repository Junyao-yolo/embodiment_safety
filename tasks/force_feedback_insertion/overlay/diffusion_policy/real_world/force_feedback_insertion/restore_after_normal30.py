"""Resume the previous DP training when the interactive test process exits."""
import json
import os
from pathlib import Path
import signal
import subprocess


def main():
    subprocess.run(['docker', 'exec', 'zbr_franka', 'tmux', 'wait-for',
                    'dp_normal30_finished'], check=True)
    subprocess.run(['tmux', 'kill-session', '-t', 'dp_real_policy_A0'], check=False)
    path = Path(__file__).parent/'previous_tasks.json'
    record = json.loads(path.read_text())
    job = record['old_dp']
    process = Path('/proc')/str(job['pid'])
    if not process.exists():
        job['status'] = 'exited'
    else:
        if b'front_camera_train50_v001' not in (process/'cmdline').read_bytes():
            raise RuntimeError('Previous training PID belongs to another process')
        if os.getpgid(job['pid']) != job['process_group']:
            raise RuntimeError('Previous training process group changed')
        os.killpg(job['process_group'], signal.SIGCONT)
        job['status'] = 'running'
    path.write_text(json.dumps(record, indent=2)+'\n')
    print('Real-robot test process ended; previous DP status:', job['status'], flush=True)


if __name__ == '__main__':
    main()
