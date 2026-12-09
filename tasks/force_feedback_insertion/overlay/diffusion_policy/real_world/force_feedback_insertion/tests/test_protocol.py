import unittest
from unittest.mock import patch
import io
import json
import tempfile
import time
from types import SimpleNamespace
from pathlib import Path
from force_dp.force import history, ForceStream
from make_schedule import schedule
import capture_start
import record_force


class ProtocolTests(unittest.TestCase):
    def test_native_franka_units_and_source_timestamps(self):
        message = SimpleNamespace(K_F_ext_hat_K=[1., -2., 3., .1, -.2, .3],
            header=SimpleNamespace(seq=42, stamp=SimpleNamespace(to_nsec=lambda: 123456789)))
        event = record_force.sample_event(message, 10.)
        self.assertEqual(event['values'], [1., -2., 3., .1, -.2, .3])
        self.assertEqual(event['source_stamp_ns'], 123456789)
        self.assertEqual(event['mono'], 10.)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'force.jsonl'
            now = time.monotonic()
            rows = [dict(kind='sample', mono=now-.2+i*.02, received_mono=now-.2+i*.02,
                         source_stamp_ns=i*20000000, sequence=i, values=event['values']) for i in range(10)]
            path.write_text(''.join(json.dumps(row)+'\n' for row in rows))
            stream = ForceStream(path)
            try:
                _, result = stream.snapshot()
                self.assertEqual(result['values'][-1], event['values'])
            finally:
                stream.close()

    def test_capture_start_only_reads_robot_state(self):
        state = dict(pose=[0, 0, 0, 0, 0, 0, 1], vel=[0]*6, gripper_pos=.01)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'start.json'
            with patch('sys.argv', ['capture_start.py', '--output', str(path)]), \
                 patch('urllib.request.urlopen', return_value=io.BytesIO(json.dumps(state).encode())) as call:
                capture_start.main()
            self.assertEqual(call.call_count, 1)
            self.assertTrue(call.call_args.args[0].full_url.endswith('/getstate'))
            self.assertEqual(json.loads(path.read_text())['pose'], state['pose'])

    def samples(self):
        return [dict(mono=i * .02, received_mono=i * .02 + .001,
                     sequence=i, source_stamp_ns=i*20000000, values=[1.5] * 6) for i in range(20)]

    def test_history_excludes_future_and_late_receipts(self):
        samples = self.samples()
        samples[10]['received_mono'] = .4
        h = history(samples, .221)
        self.assertNotIn(10, h['sequence'])
        self.assertEqual(h['sequence'][-1], 11)
        self.assertEqual(len(h['values']), 10)
        self.assertAlmostEqual(h['values'][0][0], 1.5)

    def test_stale_force_is_not_a_zero_observation(self):
        with self.assertRaisesRegex(ValueError, 'stale'):
            history(self.samples(), 1.)

    def test_snapshot_waits_for_fresh_force_history(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'force.jsonl'
            path.touch()
            stream = ForceStream(path)
            old = self.samples()
            fresh = [dict(s, mono=s['mono']+.6, received_mono=s['received_mono']+.6)
                     for s in old]
            try:
                with patch.object(stream, 'poll',
                        side_effect=lambda: stream.samples.extend(fresh if stream.samples else old)), \
                     patch('force_dp.force.time.monotonic', side_effect=[1., 1., 1.01]), \
                     patch('force_dp.force.time.sleep'):
                    decision, result = stream.snapshot(wait_s=.75)
                self.assertEqual(decision, 1.01)
                self.assertAlmostEqual(result['mono'][-1], .98)
                self.assertEqual(len(result['values']), 10)
            finally:
                stream.close()

    def test_snapshot_stops_when_force_does_not_recover(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'force.jsonl'
            path.touch()
            stream = ForceStream(path)
            stream.samples.extend(self.samples())
            try:
                with patch('force_dp.force.time.monotonic', side_effect=[1., 1., 1.8]), \
                     patch('force_dp.force.time.sleep'), \
                     self.assertRaisesRegex(ValueError, 'stale'):
                    stream.snapshot(wait_s=.75)
            finally:
                stream.close()

    def test_exact_48_balanced_trials(self):
        rows = schedule()
        self.assertEqual(len(rows), 48)
        keys = {(r['configuration'], r['variant'], r['seed']) for r in rows}
        self.assertEqual(len(keys), 48)
        for condition in ('normal', 'lateral', 'angular'):
            for variant in ('A', 'B'):
                for seed in (0, 1):
                    self.assertEqual(sum(r['condition'] == condition and r['variant'] == variant
                                         and r['seed'] == seed for r in rows), 4)


if __name__ == '__main__':
    unittest.main()
