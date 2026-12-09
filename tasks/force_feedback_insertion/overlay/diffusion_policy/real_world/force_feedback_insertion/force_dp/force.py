"""Causal force histories from the selected Franka or Kunwei recorder."""
import json
from pathlib import Path
import subprocess
import time
from collections import deque

HISTORY = 10
MAX_AGE = 0.15
SOURCE = 'franka.K_F_ext_hat_K'
KUNWEI_SOURCE = 'kunwei.KWR75.ethercat'


class ForceHistoryUnavailable(ValueError):
    """A current, continuous force history is not available yet."""


def history(samples, decision_mono, count=HISTORY, max_age=MAX_AGE):
    selected = [s for s in samples if s['mono'] <= decision_mono
                and s['received_mono'] <= decision_mono][-count:]
    if len(selected) != count:
        raise ForceHistoryUnavailable('Insufficient force history')
    stamps = [s['mono'] for s in selected]
    if any(b <= a or b-a > max_age for a,b in zip(stamps, stamps[1:])):
        raise ForceHistoryUnavailable('Force history has a timestamp gap or reversal')
    if decision_mono-stamps[-1] > max_age:
        raise ForceHistoryUnavailable(f'Force sample is stale: age={decision_mono-stamps[-1]:.3f}s')
    return dict(values=[s['values'] for s in selected], mono=stamps,
                received_mono=[s['received_mono'] for s in selected],
                sequence=[s['sequence'] for s in selected],
                source_stamp_ns=[s['source_stamp_ns'] for s in selected])


class ForceStream:
    def __init__(self, path, source=SOURCE):
        self.file = open(path)
        self.samples = deque(maxlen=2000)
        self.buffer = ''
        self.process = None
        self.source = source

    @classmethod
    def start(cls, path, settings):
        root = Path(__file__).resolve().parents[1]
        source = settings.get('force_source', SOURCE)
        if source == KUNWEI_SOURCE:
            command = ['bash', str(root/'run.sh'), 'kunwei-force', '--output', str(path),
                       '--interface', settings['force_interface'],
                       '--raw-unit', settings['force_raw_unit']]
            if settings.get('force_baseline'):
                command += ['--baseline', settings['force_baseline']]
        elif source == SOURCE:
            command = ['bash', str(root/'run.sh'), 'force', '--output', str(path),
                       '--master-uri', settings['ros_master_uri'], '--topic', settings['force_topic']]
        else:
            raise ValueError(f'Unknown force source: {source}')
        process = subprocess.Popen(command)
        stream = None
        deadline = time.monotonic()+10
        try:
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    raise RuntimeError(f'Force recorder exited: {process.returncode}')
                if stream is None and Path(path).exists():
                    stream = cls(path, source=source)
                    stream.process = process
                if stream is not None:
                    try:
                        stream.snapshot()
                        return stream
                    except ValueError:
                        pass
                time.sleep(.05)
            raise RuntimeError('Force history did not become ready')
        except BaseException:
            if stream is not None:
                stream.close()
            else:
                process.terminate()
                process.wait(timeout=5)
            raise

    def poll(self):
        self.buffer += self.file.read()
        lines = self.buffer.split('\n')
        self.buffer = lines.pop()
        for line in lines:
            event = json.loads(line)
            if event['kind'] == 'error':
                raise RuntimeError(event['text'])
            if event['kind'] == 'metadata' and event['source'] != self.source:
                raise ValueError(f'Expected force source {self.source}')
            if event['kind'] == 'sample':
                self.samples.append(event)

    def snapshot(self, wait_s=0):
        deadline = time.monotonic() + wait_s
        waiting = False
        while True:
            if self.process is not None and self.process.poll() is not None:
                raise RuntimeError('Force recorder stopped')
            self.poll()
            decision = time.monotonic()
            try:
                result = history(self.samples, decision)
            except ForceHistoryUnavailable as exc:
                if decision >= deadline:
                    raise
                if not waiting:
                    print(f'等待新的连续力数据，暂不发动作：{exc}', flush=True)
                    waiting = True
                time.sleep(min(.01, deadline-decision))
            else:
                return decision, result

    def close(self):
        self.file.close()
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            self.process.wait(timeout=5)
