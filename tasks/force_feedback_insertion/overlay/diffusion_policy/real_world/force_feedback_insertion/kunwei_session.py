"""Save the KWR75A start pose, measure a static baseline, and prepare the shared dataset."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

TASK = Path(__file__).resolve().parent


def analyze(path):
    events = [json.loads(line) for line in path.read_text().splitlines()]
    samples = [r for r in events if r['kind'] == 'sample']
    if len(samples) < 100:
        raise ValueError('Need at least 100 sensor samples for a static baseline')
    raw = np.asarray([r['raw'] for r in samples], dtype=float)
    t = np.asarray([r['mono'] for r in samples])
    dt = np.diff(t)
    median = np.median(raw, axis=0)
    mad = np.median(np.abs(raw-median), axis=0)
    spikes = np.any(np.abs(raw-median) > np.maximum(10*1.4826*mad, 10.), axis=1)
    report = dict(samples=len(raw), observed_hz=(len(raw)-1)/(t[-1]-t[0]),
                  units=['count']*6, mean_raw=raw.mean(axis=0).tolist(),
                  std_raw=raw.std(axis=0).tolist(), min_raw=raw.min(axis=0).tolist(),
                  max_raw=raw.max(axis=0).tolist(),
                  max_step_raw=np.abs(np.diff(raw, axis=0)).max(axis=0).tolist(),
                  max_period_s=float(dt.max()), nonpositive_periods=int(np.sum(dt <= 0)),
                  stale_gaps=int(np.sum(dt > .15)),
                  invalid_samples=int(np.sum(~np.isfinite(raw).all(axis=1))),
                  communication_bad=int(samples[-1]['bad']-samples[0]['bad']),
                  static_spike_candidates=int(np.sum(spikes)),
                  constant_stream=bool(np.all(raw == raw[0])),
                  source=str(path.resolve()), recorded_unix=time.time())
    report['acceptable_static_baseline'] = not any(report[k] for k in
        ('nonpositive_periods', 'stale_gaps', 'invalid_samples', 'communication_bad',
         'static_spike_candidates', 'constant_stream'))
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['save-start', 'baseline', 'prepare', 'collect'])
    p.add_argument('--run-dir', type=Path, default=TASK/'kunwei_20261126')
    args = p.parse_args()
    run = args.run_dir.resolve()
    settings_path = run/'settings.json'
    settings = json.loads(settings_path.read_text())
    if args.mode == 'save-start':
        subprocess.run([sys.executable, str(TASK/'capture_start.py'),
                        '--output', str(run/'start.json')], check=True)
        start = json.loads((run/'start.json').read_text())
        xyz = np.asarray(start['pose'][:3])
        start['hardware'] = dict(sensor='KWR75A', supplier_adapter=True,
            additional_adapter=False, nominal_stack_height_m=.0315,
            sensor_mass_kg=.26, control_orientation='fixed at saved quaternion')
        start['workspace_xyz_m'] = dict(low=(xyz+[-.10, -.10, -.15]).tolist(),
                                       high=(xyz+[.20, .20, .15]).tolist())
        (run/'start.json').write_text(json.dumps(start, indent=2)+'\n')
        print(json.dumps({'pose':start['pose'], 'workspace_xyz_m':start['workspace_xyz_m']}, indent=2))
    elif args.mode == 'baseline':
        start = json.loads((run/'start.json').read_text())
        log = run/f'static_{time.time_ns()}.jsonl'
        subprocess.run([sys.executable, str(TASK/'record_kunwei.py'), '--output', str(log),
                        '--interface', settings['force_interface'], '--seconds', '10',
                        '--raw-unit', 'counts'], check=True)
        report = analyze(log)
        report['reference_pose'] = start['pose']
        report['scope'] = 'fixed-pose offset; no gravity compensation; no spike filtering'
        (run/'stability.json').write_text(json.dumps(report, indent=2)+'\n')
        print(json.dumps(report, indent=2), flush=True)
        if not report['acceptable_static_baseline']:
            raise RuntimeError('Static baseline needs inspection before collection')
        with (run/'baseline.json').open('x') as f:
            json.dump(report, f, indent=2)
    elif args.mode == 'collect':
        baseline = json.loads((run/'baseline.json').read_text())
        if not baseline['acceptable_static_baseline']:
            raise ValueError('Static baseline has not passed')
        subprocess.run(['bash', str(TASK/'run.sh'), 'collect20',
                        '--start', str(run/'start.json'), '--settings', str(settings_path),
                        '--output-root', str(run/'data'), '--group-prefix', 'kunwei20261126'], check=True)
    else:
        batch = json.loads((run/'data/batch.json').read_text())
        if batch['counts'] != dict(train=16, val=4):
            raise ValueError('The 16/4 collection is not complete')
        subprocess.run([sys.executable, str(TASK/'prepare.py'), '--sessions',
                        *batch['train_sessions'], *batch['validation_sessions'],
                        '--val-groups', *batch['val_groups'], '--output', str(run/'prepared')], check=True)


if __name__ == '__main__':
    main()
