import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
import evaluate
from force_dp.hardware import EnvConfig
from force_dp.force import SOURCE


class EvaluationTests(unittest.TestCase):
    def run_trial(self, latency=.24, stop_before_motion=False, takeover=False, resume=False, end_steps=2):
        clock = [0.]
        events = []
        state = dict(responses=0, steps=0, resets=0, actions=[], took_over=False, resumed=False)
        class Env:
            latest_full_resolution_images = {}
            latest_full_resolution_timestamps_ns = {}
            policy_observation = {}
            last_command = {}
            last_action = np.zeros(7)
            @property
            def unwrapped(self): return self
            def refresh_observation(self):
                self.observation_timing = dict(state_request_mono=clock[0],
                                               camera_received_mono={'camera': clock[0]})
                events.append('refresh')
                return {'captured': clock[0]}
            def reset(self):
                state['resets'] += 1
                events.append('reset')
                return self.refresh_observation(), {}
            def check_observation_age(self, timing, now):
                if evaluate.conditioning_age(timing, now) > .3:
                    raise AssertionError('Current observation must be fresh')
            def step(self, action):
                self.last_action = action.copy()
                self.last_command = dict(mono=clock[0])
                state['steps'] += 1
                state['actions'].append(action.tolist())
                events.append('step')
                clock[0] += .1
                return self.refresh_observation(), 0., False, False, {}
        env = Env()
        class Labels:
            def arm(self): pass
            def disarm(self): pass
            def press(self, key): pass
            def release(self, key): pass
            def take_resume(self):
                if resume and state['steps'] == 2 and not state['resumed']:
                    state['resumed'] = True
                    return True
                return False
            def take(self):
                if stop_before_motion and state['responses'] >= 2: return 'failure'
                return 'success' if state['steps'] == (4 if resume else end_steps) else None
        class Raw:
            def __init__(self, root): self.directory = root/'full_resolution/mock'
            def capture(self, *args): return {}
            def finish(self, *args): pass
        policy = dict(variant='A', n_action_steps=2,
                      collection=dict(force_source=SOURCE, action_scale=EnvConfig.ACTION_SCALE.tolist(),
                                      compliance=EnvConfig.COMPLIANCE_PARAM))
        messages = []
        def mouse_action(action):
            requests = sum(m['command'] == 'action' for m in messages)
            if takeover and requests >= 2 and not state['took_over']:
                state['took_over'] = True
                return np.array([-.2, 0, 0, 0, 0, 0, 0]), True
            return np.zeros(7), False
        mouse = SimpleNamespace(action=mouse_action,
            expert=SimpleNamespace(device_opened=True, process=SimpleNamespace(is_alive=lambda: True)))
        def readable(readers, *args):
            if takeover and state['steps'] == 0:
                return [], [], []
            return readers, [], []
        def receive(client):
            if not messages: return policy
            if messages[-1]['command'] == 'reset': return dict(ok=True)
            state['responses'] += 1
            if state['responses'] >= 2: events.append('policy_response')
            clock[0] += latency
            return dict(action=np.ones((2, 7))*.1, inference_s=latency)
        def confirm(prompt):
            self.assertEqual(state['steps'], 0)
            events.append('confirm_test' if state['resets'] else 'confirm_reset')
        force = SimpleNamespace(snapshot=lambda **kwargs: (clock[0], {}), close=lambda: None)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'start.json').write_text('{}')
            (root/'settings.json').write_text('{}')
            argv = ['evaluate.py', '--start', str(root/'start.json'), '--socket', '/tmp/mock.sock',
                    '--configuration', 'dev_normal01', '--phase', 'development',
                    '--settings', str(root/'settings.json'), '--output-root', str(root/'data')]
            with patch('sys.argv', argv), patch.object(evaluate.socket, 'socket', return_value=Mock()), \
                 patch.object(evaluate.time, 'monotonic', side_effect=lambda: clock[0]), \
                 patch.object(evaluate, 'wait_for_operator', side_effect=confirm), \
                 patch.object(evaluate, 'TrialControls', Labels), \
                 patch.object(evaluate, 'close_collection_resources'), \
                 patch.object(evaluate.select, 'select', side_effect=readable), \
                 patch.object(evaluate.time, 'sleep', side_effect=lambda dt: clock.__setitem__(0, clock[0]+dt)), \
                 patch('force_dp.spacemouse.InsertionSpaceMouse', return_value=mouse), \
                 patch('force_dp.hardware.InsertionEnv', return_value=env), \
                 patch('force_dp.force.ForceStream.start', return_value=force), \
                 patch('force_dp.observation.policy_observation', side_effect=lambda obs, wrench, variant: {'t': obs['captured']}), \
                 patch('force_dp.ipc.send', side_effect=lambda client, msg: messages.append(msg)), \
                 patch('force_dp.ipc.receive', side_effect=receive), \
                 patch('full_resolution_recorder.FullResolutionRecorder', Raw), \
                 patch('pynput.keyboard.Listener', return_value=Mock()):
                error = None
                try:
                    evaluate.main()
                except RuntimeError as exc:
                    error = str(exc)
            meta = json.loads(next((root/'data/sessions').glob('*/session.json')).read_text())
        state['policy_requests'] = [m for m in messages if m['command'] == 'action']
        state['history_resets'] = sum(m['command'] == 'reset' for m in messages)
        return state, events, meta, error

    def test_confirm_reset_then_confirm_test_and_execute_two_fresh_steps(self):
        state, events, meta, error = self.run_trial()
        self.assertIsNone(error)
        self.assertEqual(state['steps'], 2)
        self.assertEqual(meta['counts']['success'], 1)
        self.assertLess(events.index('confirm_reset'), events.index('reset'))
        self.assertLess(events.index('reset'), events.index('confirm_test'))
        self.assertLess(events.index('confirm_test'), events.index('step'))

    def test_expired_policy_does_not_issue_a_robot_action(self):
        state, events, meta, error = self.run_trial(latency=.8)
        self.assertEqual(state['steps'], 0)
        self.assertIn('observation age budget', error)
        self.assertEqual(meta['status'], 'error')

    def test_stop_during_first_inference_prevents_first_action(self):
        state, events, meta, error = self.run_trial(stop_before_motion=True)
        self.assertIsNone(error)
        self.assertEqual(state['steps'], 0)
        self.assertEqual(meta['status'], 'cancelled')

    def test_timeout_during_inference_prevents_action(self):
        state, events, meta, error = self.run_trial(latency=61.)
        self.assertIsNone(error)
        self.assertEqual(state['steps'], 0)
        self.assertEqual(meta['termination_reason'], 'timeout')

    def test_takeover_acts_while_inference_is_pending_and_latches_after_release(self):
        state, events, meta, error = self.run_trial(takeover=True)
        self.assertIsNone(error)
        self.assertLess(events.index('step'), events.index('policy_response'))
        self.assertEqual(meta['policy_steps'], 0)
        self.assertEqual(meta['human_steps'], 2)
        self.assertEqual(meta['intervention_count'], 1)
        self.assertTrue(meta['assisted_success'])
        self.assertFalse(meta['autonomous_success'])
        self.assertEqual(state['actions'][0][0], -.2)
        self.assertEqual(state['actions'][1], [0]*7)

    def test_explicit_resume_resets_history_and_does_not_count_assisted_success_as_autonomous(self):
        state, events, meta, error = self.run_trial(takeover=True, resume=True)
        self.assertIsNone(error)
        self.assertEqual(meta['human_steps'], 2)
        self.assertEqual(meta['policy_steps'], 2)
        self.assertEqual(state['history_resets'], 2)
        self.assertTrue(meta['assisted_success'])
        self.assertFalse(meta['autonomous_success'])
        self.assertIsNotNone(meta['interventions'][0]['end_mono'])

    def test_policy_history_uses_adjacent_control_steps_instead_of_planning_calls(self):
        state, events, meta, error = self.run_trial(end_steps=4)
        self.assertIsNone(error)
        first = state['policy_requests'][1]['observations']
        self.assertEqual(first[0], first[1])
        next_frames = state['policy_requests'][2]['observations']
        self.assertAlmostEqual(next_frames[1]['t']-next_frames[0]['t'], .1)


if __name__ == '__main__':
    unittest.main()
