"""Offline checks against the original real-robot collector dependencies."""
import os
import copy
import queue
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch
from types import SimpleNamespace

root = Path(os.environ.get('HIL_SERL_ROOT', '/home/cxl/hil-serl'))
for name in ('examples', 'serl_robot_infra', 'serl_launcher'):
    sys.path.insert(0, str(root / name))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault('DISPLAY', ':1')
os.environ.setdefault('XAUTHORITY', '/tmp/ns_reward_manual.xauth')
os.environ.setdefault('JAX_PLATFORMS', 'cpu')

import numpy as np
import gymnasium as gym
from scipy.spatial.transform import Rotation
from force_dp.hardware import make_config, make_environment, EnvConfig, InsertionEnv, PlugInsertEnv, FrankaEnv, TimestampedCapture, CameraStreamUnavailable
from force_dp.spacemouse import InsertionSpaceMouse
from force_dp.observation import StaleObservation
import collect


class OriginalCollectionTests(unittest.TestCase):
    def test_camera_timeout_exits_instead_of_entering_relaunch_prompt(self):
        source = SimpleNamespace(name='wrist_2', read=Mock(side_effect=queue.Empty))
        capture = TimestampedCapture(source)
        with self.assertRaises(CameraStreamUnavailable) as raised:
            capture.read()
        self.assertEqual(raised.exception.camera, 'wrist_2')
        self.assertFalse(hasattr(capture, 'last_read_mono'))

    def test_cached_observation_is_replaced_before_the_next_action(self):
        base = SimpleNamespace(observation_timing={}, latest_full_resolution_images={'new': 1},
                               latest_full_resolution_timestamps_ns={'new': 2},
                               check_observation_age=Mock(side_effect=[StaleObservation('old'), None]))
        env = SimpleNamespace(unwrapped=base, refresh_observation=Mock(return_value={'fresh': True}))
        force = SimpleNamespace(snapshot=Mock(side_effect=[(1., {'old': True}), (2., {'fresh': True})]))
        raw = SimpleNamespace(capture=Mock(return_value={'frame': 1}))
        obs, refs, decision, wrench = collect.ready_observation(env, force, raw, {}, {})
        self.assertEqual((obs, refs, decision, wrench),
                         ({'fresh': True}, {'frame': 1}, 2., {'fresh': True}))
        env.refresh_observation.assert_called_once()
        self.assertEqual(base.check_observation_age.call_count, 2)

    def test_fresh_read_must_still_pass_the_age_limit(self):
        base = SimpleNamespace(observation_timing={}, latest_full_resolution_images={},
                               latest_full_resolution_timestamps_ns={},
                               check_observation_age=Mock(side_effect=[StaleObservation('old'),
                                                                      StaleObservation('camera=0.9s')]))
        env = SimpleNamespace(unwrapped=base, refresh_observation=Mock(return_value={}))
        force = SimpleNamespace(snapshot=Mock(return_value=(1., {})))
        raw = SimpleNamespace(capture=Mock(return_value={}))
        with self.assertRaisesRegex(StaleObservation, 'camera=0.9s'):
            collect.ready_observation(env, force, raw, {}, {})
        env.refresh_observation.assert_called_once()

    def test_refresh_preserves_original_observation_wrappers_without_robot_actions(self):
        class FakeEnv(gym.Env):
            def __init__(self, *args):
                self.action_space = gym.spaces.Box(-1., 1., shape=(7,), dtype=np.float32)
                shapes = dict(tcp_pose=7, tcp_vel=6, gripper_pose=1, tcp_force=3, tcp_torque=3)
                self.observation_space = gym.spaces.Dict(dict(
                    state=gym.spaces.Dict({k: gym.spaces.Box(-np.inf, np.inf, shape=(v,), dtype=np.float64)
                                           for k, v in shapes.items()}),
                    images=gym.spaces.Dict({k: gym.spaces.Box(0, 255, shape=(224, 224, 3), dtype=np.uint8)
                                            for k in ('wrist_1', 'wrist_2', 'side_policy')})))
                self.pose = np.array([.5, .1, .2, 0, 0, 0, 1.])
                self.reads = self.resets = self.steps = 0
            def _update_currpos(self):
                self.reads += 1
            def _get_obs(self):
                obs = dict(state=dict(tcp_pose=self.pose.copy(), tcp_vel=np.zeros(6),
                           gripper_pose=np.array([.04]), tcp_force=np.zeros(3), tcp_torque=np.zeros(3)),
                           images={k: np.full((224, 224, 3), self.reads, dtype=np.uint8)
                                   for k in ('wrist_1', 'wrist_2', 'side_policy')})
                self.policy_observation = copy.deepcopy(obs)
                return obs
            def reset(self, **kwargs):
                self.resets += 1
                self._update_currpos()
                return self._get_obs(), {}
            def step(self, action):
                self.steps += 1
                raise AssertionError('Refresh must not issue an action')
        expert = SimpleNamespace(device_opened=True)
        with patch('force_dp.hardware.InsertionEnv', FakeEnv), \
                patch('franka_env.envs.wrappers.SpaceMouseExpert', return_value=expert):
            env = make_environment({}, {})
        initial, _ = env.reset()
        env.unwrapped.pose[0] += .01
        fresh = env.refresh_observation()
        self.assertEqual(env.unwrapped.resets, 1)
        self.assertEqual(env.unwrapped.steps, 0)
        self.assertEqual(fresh['state'].shape, initial['state'].shape)
        self.assertEqual(fresh['wrist_1'].shape, (1, 128, 128, 3))
        self.assertTrue(np.all(fresh['wrist_1'] == 2))
        self.assertAlmostEqual(env.unwrapped.policy_observation['state']['tcp_pose'][0], .51)

    def test_start_moves_workspace_without_changing_controls(self):
        center = np.array([.5, .1, .2, 3.1, .02, .1])
        pose = np.r_[center[:3], Rotation.from_euler('xyz', center[3:]).as_quat()]
        cfg = make_config(dict(pose=pose.tolist(), server_url='http://example/'))
        np.testing.assert_allclose(cfg.RESET_POSE, center)
        np.testing.assert_array_equal(cfg.ACTION_SCALE, EnvConfig.ACTION_SCALE)
        self.assertEqual(cfg.COMPLIANCE_PARAM, EnvConfig.COMPLIANCE_PARAM)
        np.testing.assert_allclose(cfg.ABS_POSE_LIMIT_HIGH[:3] - center[:3], [.20, .20, .15])
        np.testing.assert_allclose(cfg.ABS_POSE_LIMIT_LOW[:3] - center[:3], [-.10, -.10, -.15])
        self.assertEqual(cfg.JOINT_RESET_PERIOD, 0)
        self.assertIs(InsertionEnv.go_to_reset, PlugInsertEnv.go_to_reset)

    def test_spacemouse_reverses_xy_keeps_z_and_preserves_policy_actions(self):
        class FakeEnv(gym.Env):
            action_space = gym.spaces.Box(-1., 1., shape=(7,), dtype=np.float32)
        expert = SimpleNamespace(get_action=lambda: (np.array([.2, -.3, .4, .5, .6, -.7]), [True, False]))
        with patch('franka_env.envs.wrappers.SpaceMouseExpert', return_value=expert):
            wrapper = InsertionSpaceMouse(FakeEnv(), action_indices=list(range(7)))
        action, active = wrapper.action(np.zeros(7))
        self.assertTrue(active)
        np.testing.assert_allclose(action[:3], [-.2, .3, .4])
        self.assertLessEqual(action[6], -.9)
        np.testing.assert_array_equal(action[3:6] * EnvConfig.ACTION_SCALE[1], np.zeros(3))
        expert.get_action = lambda: (np.zeros(6), [False, True])
        action, active = wrapper.action(np.zeros(7))
        self.assertTrue(active)
        self.assertGreaterEqual(action[6], .9)
        expert.get_action = lambda: (np.zeros(6), [False, False])
        policy_action = np.array([.3, -.2, .1, 0., 0., 0., 0.])
        action, active = wrapper.action(policy_action)
        self.assertFalse(active)
        np.testing.assert_array_equal(action, policy_action)

    def test_reset_records_actual_error_without_rejecting_the_episode(self):
        env = object.__new__(InsertionEnv)
        env.settings = {}
        env.preparation_pose = np.array([.5, .1, .2, 0, 0, 0, 1.])
        env.currpos = env.preparation_pose.copy()
        env.config = SimpleNamespace(INTER_EPISODE_DELAY=0)
        env._update_currpos = lambda: None
        env._get_obs = lambda: {}
        with patch.object(PlugInsertEnv, 'reset', return_value=({}, {})) as reset:
            _, info = env.reset()
            reset.assert_called_once_with(joint_reset=False)
            self.assertEqual(info['position_error_m'], 0.)
            env.currpos[0] += .01
            env.currpos[3:] = Rotation.from_rotvec([0, 0, .05]).as_quat()
            _, info = env.reset()
            self.assertAlmostEqual(info['position_error_m'], .01)
            self.assertAlmostEqual(info['angle_error_rad'], .05)
            np.testing.assert_array_equal(info['actual_pose'], env.currpos)

    def test_reset_opens_gripper_before_cartesian_reset(self):
        env = object.__new__(InsertionEnv)
        env.url = 'http://example/'
        env.gripper_sleep = 0
        env.preparation_pose = np.array([.5, .1, .2, 0, 0, 0, 1.])
        env.currpos = env.preparation_pose.copy()
        env.config = SimpleNamespace(INTER_EPISODE_DELAY=0)
        env._update_currpos = lambda: None
        env._get_obs = lambda: {}
        events = []
        def post(url):
            events.append(url)
            return Mock()
        def reset(*args, **kwargs):
            events.append('reset')
            return {}, {}
        with patch('experiments.ns_reward_insert.wrapper.requests.post', side_effect=post), \
                patch.object(FrankaEnv, 'reset', side_effect=reset):
            env.reset()
        self.assertEqual(events, ['http://example/open_gripper', 'reset'])

    def test_gripper_actions_record_only_commands_sent_to_the_robot(self):
        env = object.__new__(InsertionEnv)
        env.url = 'http://example/'
        env.gripper_sleep = 0
        env.last_gripper_act = 0
        env._gripper_command = 0
        env.currpos = np.array([.5, .1, .2, 0, 0, 0, 1.])
        env.action_scale = EnvConfig.ACTION_SCALE
        with patch('experiments.ns_reward_insert.wrapper.requests.post') as post, \
                patch.object(FrankaEnv, '_send_pos_command'):
            env._send_gripper_command(-1.)
            env._send_pos_command(env.currpos.copy())
            self.assertEqual(env.last_action[6], -1.)
            self.assertEqual(env.last_command['gripper']['action'], -1.)
            env._send_gripper_command(-1.)
            env._send_pos_command(env.currpos.copy())
            self.assertEqual(env.last_action[6], 0.)
            env._send_gripper_command(0.)
            env._send_gripper_command(1.)
            env._send_pos_command(env.currpos.copy())
            self.assertEqual(env.last_action[6], 1.)
        self.assertEqual([c.args[0] for c in post.call_args_list],
                         ['http://example/close_gripper', 'http://example/open_gripper'])

    def test_failure_does_not_consume_success_quota_and_resets_are_not_recorded(self):
        events = []
        class Labels:
            pending = iter([None, 'failure', None, 'success'])
            def disarm(self): pass
            def arm(self): pass
            def take(self): return next(self.pending)
        class Raw:
            def __init__(self, root):
                events.append('recorder')
                self.directory = root / 'full_resolution' / 'mock'
            def capture(self, images, stamps): return {}
            def finish(self, *args): pass
        class Env:
            action_space = SimpleNamespace(shape=(7,))
            spacemouse = SimpleNamespace(expert=SimpleNamespace(process=SimpleNamespace(is_alive=lambda: True)))
            latest_full_resolution_images = {}
            latest_full_resolution_timestamps_ns = {}
            policy_observation = {'state': {}}
            observation_timing = {}
            last_action = np.zeros(7)
            last_command = {}
            resets = 0
            @property
            def unwrapped(self): return self
            def reset(self):
                events.append('reset')
                self.resets += 1
                return {}, dict(position_error_m=0., angle_error_rad=0., actual_pose=[0]*7,
                                original_state_obs=np.zeros(20))
            def check_observation_age(self, *args): pass
            def refresh_observation(self):
                events.append('refresh')
                return {}
            def step(self, action):
                events.append('step')
                return {}, 0., False, False, {}
        env = Env()
        force = SimpleNamespace(snapshot=lambda **kwargs: (1., {}))
        with tempfile.TemporaryDirectory() as tmp:
            store = collect.SessionStore(tmp, config_path=None)
            store.manifest.update(group='g1', condition='normal')
            def confirm(prompt):
                if store.manifest['status'] == 'waiting_for_recording':
                    events.append('confirm_recording')
                else:
                    self.assertEqual(store.manifest['status'], 'waiting_for_next')
                    self.assertEqual(len(store.manifest['episodes']), 1)
                    self.assertEqual(env.resets, 1)
                    events.append('confirm_next')
            with patch.object(collect, 'wait_for_operator', side_effect=confirm), \
                 patch.object(collect, 'FullResolutionRecorder', Raw):
                collect.run_collection(env, Labels(), store, episodes=1, force=force)
            self.assertEqual(events, ['reset', 'confirm_recording', 'refresh', 'recorder', 'step',
                                      'confirm_next', 'reset', 'confirm_recording', 'refresh', 'recorder', 'step'])
            self.assertEqual(env.resets, 2)
            self.assertEqual(store.manifest['counts'], dict(success=1, failure=1))
            self.assertEqual([e['steps'] for e in store.manifest['episodes']], [1, 1])
            self.assertTrue(all(e['reset']['position_error_m'] == 0.
                                for e in store.manifest['episodes']))

    def test_confirmation_discards_enter_buffered_during_recording(self):
        events = []
        with patch.object(collect.sys, 'stdin') as stdin, \
             patch.object(collect.termios, 'tcflush', side_effect=lambda *args: events.append('flush')), \
             patch('builtins.input', side_effect=lambda prompt: events.append('confirm')), \
             patch.object(collect.time, 'sleep'):
            stdin.isatty.return_value = True
            collect.wait_for_operator('next')
        self.assertEqual(events, ['flush', 'confirm'])


    def test_kunwei_success_waits_for_final_return_check(self):
        from force_dp.preparation_check import apply_return_result
        class Labels:
            pending=iter([None,"success"])
            def disarm(self):pass
            def arm(self):pass
            def take(self):return next(self.pending)
        class Raw:
            def __init__(self,root):self.directory=root/"full_resolution"/"mock"
            def capture(self,*args):return {}
            def finish(self,*args):pass
        class Env:
            action_space=SimpleNamespace(shape=(7,))
            spacemouse=SimpleNamespace(expert=SimpleNamespace(process=SimpleNamespace(is_alive=lambda:True)))
            latest_full_resolution_images={}
            latest_full_resolution_timestamps_ns={}
            policy_observation={"state":{}}
            observation_timing={}
            last_action=np.zeros(7)
            last_command={}
            resets=0
            steps=0
            @property
            def unwrapped(self):return self
            def reset(self):
                self.resets+=1
                return {},dict(position_error_m=0.,angle_error_rad=0.,actual_pose=[0]*7)
            def refresh_observation(self):return {}
            def check_observation_age(self,*args):pass
            def step(self,action):
                self.steps+=1
                return {},0.,False,False,{}
        env=Env()
        force=SimpleNamespace(snapshot=lambda **kwargs:(1.,{}))
        with tempfile.TemporaryDirectory() as tmp:
            store=collect.SessionStore(tmp,config_path=None)
            store.manifest.update(group="g",condition="normal",force_source="kunwei.KWR75.ethercat")
            def check(env,force,store):
                path=f"check{env.resets}.json"
                report={"passed":True}
                apply_return_result(store.manifest,report,path)
                store.manifest["last_preparation_force_check"]={"path":path,"passed":True}
                return report
            with patch.object(collect,"wait_for_operator"),patch.object(collect,"FullResolutionRecorder",Raw),patch("force_dp.preparation_check.check_preparation",side_effect=check):
                collect.run_collection(env,Labels(),store,episodes=1,force=force)
            self.assertEqual(env.resets,2)
            self.assertEqual(env.steps,1)
            self.assertEqual(store.manifest["counts"]["success"],1)
            self.assertEqual(store.manifest["episodes"][0]["force_quality"],"qualified")


if __name__ == '__main__':
    unittest.main()
