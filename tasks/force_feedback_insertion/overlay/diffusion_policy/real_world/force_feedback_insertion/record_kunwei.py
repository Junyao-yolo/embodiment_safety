"""Record KWR75 EtherCAT samples in sensor-frame N and Nm, retaining raw counts."""
import argparse
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

SOURCE = 'kunwei.KWR75.ethercat'
FACTOR = 9.80665 / 10000
READER = Path('/mnt/data2/wjy_SERL/Kunwei/live_view/ethercat_reader.py')
SITE = READER.parent / '.venv/lib/python3.10/site-packages'


def sample_event(event, received, factor=FACTOR, bias=None):
    raw = event['raw']
    if len(raw) != 6 or not all(isinstance(x, int) for x in raw):
        raise ValueError('Expected six signed INT32 force/torque counts')
    unzeroed = [x * factor for x in raw]
    values = [x - b for x, b in zip(unzeroed, bias or [0.] * 6)]
    if not all(math.isfinite(x) for x in values):
        raise ValueError('Nonfinite sensor measurement')
    return dict(kind='sample', raw=raw, unzeroed_values=unzeroed, values=values, mono=event['mono'],
                received_mono=received, unix=event['unix'], source_stamp_ns=None,
                sequence=event['sequence'], wkc=event['wkc'], bad=event['bad'],
                polling_hz=event.get('hz'))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--interface', default='enp5s0')
    p.add_argument('--seconds', type=float, default=0)
    p.add_argument('--raw-unit', choices=['kgf', 'N', 'counts'], default='counts')
    p.add_argument('--baseline', type=Path)
    args = p.parse_args()
    factor = 1. if args.raw_unit == 'counts' else (9.80665 if args.raw_unit == 'kgf' else 1.) / 10000
    baseline = json.loads(args.baseline.read_text()) if args.baseline else None
    bias = [x * factor for x in baseline['mean_raw']] if baseline else [0.] * 6
    args.output.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env['PYTHONPATH'] = str(SITE) + os.pathsep + env.get('PYTHONPATH', '')
    child = None
    stopped = False

    def stop(*_):
        nonlocal stopped
        stopped = True
        if child is not None and child.poll() is None:
            try:
                child.stdin.write('stop\n')
                child.stdin.flush()
            except (BrokenPipeError, OSError):
                pass

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    count, first, last = 0, None, None
    sums, squares = [0.] * 6, [0.] * 6
    started = time.monotonic()
    with args.output.open('x', buffering=1) as out:
        metadata = dict(kind='metadata', source=SOURCE, model='KWR75A', frame='sensor',
                        units=['count']*6 if args.raw_unit == 'counts' else ['N']*3+['Nm']*3,
                        interface=args.interface,
                        raw_to_si=factor, raw_unit=args.raw_unit, bias_si=bias,
                        tare='fixed_preparation_pose' if baseline else 'none',
                        baseline=str(args.baseline) if baseline else None, nominal_output_hz=50,
                        unit_conversion_verified=args.raw_unit != 'counts',
                        timestamp_kind='host EtherCAT read and recorder receipt; no device timestamp')
        out.write(json.dumps(metadata)+'\n')
        child = subprocess.Popen([sys.executable, '-u', str(READER), args.interface],
                                 env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                 text=True, bufsize=1)
        try:
            for line in child.stdout:
                received = time.monotonic()
                event = json.loads(line)
                if event['kind'] == 'error':
                    out.write(json.dumps(event)+'\n')
                    raise RuntimeError(event['text'])
                if event['kind'] == 'sample':
                    event = sample_event(event, received, factor=factor, bias=bias)
                    count += 1
                    first = event['mono'] if first is None else first
                    last = event['mono']
                    for i, value in enumerate(event['values']):
                        sums[i] += value
                        squares[i] += value*value
                out.write(json.dumps(event)+'\n')
                if stopped or args.seconds > 0 and received-started >= args.seconds:
                    stop()
                    break
            if not stopped and child.poll() not in (None, 0):
                raise RuntimeError(f'Kunwei reader exited: {child.returncode}')
        finally:
            stop()
            try:
                child.wait(timeout=3)
            except subprocess.TimeoutExpired:
                child.terminate()
                child.wait(timeout=3)
            mean = [x/count for x in sums] if count else None
            std = [math.sqrt(max(0., squares[i]/count-mean[i]**2)) for i in range(6)] if count else None
            summary = dict(kind='summary', samples=count,
                           units=metadata['units'],
                           observed_hz=(count-1)/(last-first) if count > 1 else 0.,
                           mean_wrench=mean, std_wrench=std,
                           duration_s=time.monotonic()-started)
            out.write(json.dumps(summary)+'\n')
            print(json.dumps(summary), flush=True)
    if count < 10:
        raise RuntimeError('Fewer than ten valid Kunwei samples recorded')


if __name__ == '__main__':
    main()
