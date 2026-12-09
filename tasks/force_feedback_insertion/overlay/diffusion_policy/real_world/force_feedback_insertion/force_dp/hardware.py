"""Original insertion environment with a saved preparation pose and synchronized records."""
import copy
import queue
import time

import numpy as np
from scipy.spatial.transform import Rotation
from experiments.ns_reward_insert.config import EnvConfig, TrainConfig
from experiments.ns_reward_insert.wrapper import PlugInsertEnv
from experiments.ns_reward_insert.policy_images import PolicyImageResize
from franka_env.envs.franka_env import FrankaEnv
from franka_env.envs.wrappers import Quat2EulerWrapper
from force_dp.spacemouse import InsertionSpaceMouse
from force_dp.observation import StaleObservation
from franka_env.envs.relative_env import RelativeFrame
from franka_env.utils.transformations import construct_transform_matrix
from serl_launcher.wrappers.serl_obs_wrappers import SERLObsWrapper
from serl_launcher.wrappers.chunking import ChunkingWrapper, stack_obs


class CameraStreamUnavailable(RuntimeError):
    def __init__(self, camera):
        self.camera = camera
        super().__init__(f'{camera}: no camera frame arrived before the capture timeout')


def missing_cameras(camera_config):
    import pyrealsense2 as rs
    available = {d.get_info(rs.camera_info.serial_number)
                 for d in rs.context().query_devices()}
    return {name: config['serial_number'] for name, config in camera_config.items()
            if config['serial_number'] not in available}


class TimestampedCapture:
    def __init__(self, source):
        self.source = source

    def read(self):
        try:
            frame = self.source.read()
        except queue.Empty as exc:
            raise CameraStreamUnavailable(self.source.name) from exc
        self.last_read_mono = time.monotonic()
        return frame

    def __getattr__(self, name):
        return getattr(self.source, name)


def make_config(start):
    config = EnvConfig()
    pose = np.asarray(start['pose'])
    center = np.r_[pose[:3], Rotation.from_quat(pose[3:]).as_euler('xyz')]
    reference = np.asarray(EnvConfig.WORKSPACE_REFERENCE_POSE)
    config.SERVER_URL = start['server_url']
    config.TARGET_POSE = center.copy()
    config.RESET_POSE = center.copy()
    config.WORKSPACE_REFERENCE_POSE = center.copy()
    config.JOINT_RESET_PERIOD = 0
    config.RANDOM_RESET = False
    config.INTER_EPISODE_DELAY = 0
    config.ACTION_SCALE = np.asarray(EnvConfig.ACTION_SCALE).copy()
    config.ABS_POSE_LIMIT_LOW = np.asarray(EnvConfig.ABS_POSE_LIMIT_LOW).copy()
    config.ABS_POSE_LIMIT_HIGH = np.asarray(EnvConfig.ABS_POSE_LIMIT_HIGH).copy()
    config.ABS_POSE_LIMIT_LOW[:3] += center[:3] - reference[:3]
    config.ABS_POSE_LIMIT_HIGH[:3] += center[:3] - reference[:3]
    config.ABS_POSE_LIMIT_HIGH[:2] = center[:2] + 0.20
    config.ABS_POSE_LIMIT_LOW[2] = center[2] - 0.15
    config.ABS_POSE_LIMIT_HIGH[2] = center[2] + 0.15
    config.ABS_POSE_LIMIT_LOW[3:] = config.ABS_POSE_LIMIT_HIGH[3:] = center[3:]
    config.ABS_POSE_LIMIT_LOW[3] = config.ABS_POSE_LIMIT_HIGH[3] = abs(center[3])
    return config


class InsertionEnv(PlugInsertEnv):
    def __init__(self, start, settings):
        self.settings = settings
        self.preparation_pose = np.asarray(start['pose'])
        self.last_gripper_action = 0.
        self.last_gripper_command = None
        super().__init__(fake_env=False, save_video=False, config=make_config(start))
        self.capture_full_resolution = True

    def init_cameras(self, name_serial_dict=None):
        try:
            super().init_cameras(name_serial_dict)
        except BaseException:
            self.close_cameras()
            raise
        wrapped = {}
        for key, camera in self.cap.items():
            if id(camera) not in wrapped:
                wrapped[id(camera)] = TimestampedCapture(camera)
            self.cap[key] = wrapped[id(camera)]

    def _update_currpos(self):
        self.state_request_mono = time.monotonic()
        super()._update_currpos()
        self.state_received_mono = time.monotonic()

    def _get_obs(self):
        obs = super()._get_obs()
        self.observation_timing = dict(state_request_mono=self.state_request_mono,
            state_received_mono=self.state_received_mono,
            camera_received_mono={k: c.last_read_mono for k, c in self.cap.items()},
            observation_ready_mono=time.monotonic())
        self.policy_observation = copy.deepcopy(obs)
        self.policy_observation['state']['q'] = self.q.copy()
        self.policy_observation['state']['dq'] = self.dq.copy()
        return obs

    def reset(self, **kwargs):
        self.last_gripper_action = 0.
        self.last_gripper_command = None
        obs, info = super().reset(joint_reset=False)
        self._update_currpos()
        position_error = float(np.linalg.norm(self.currpos[:3] - self.preparation_pose[:3]))
        angle_error = float((Rotation.from_quat(self.currpos[3:]) *
                             Rotation.from_quat(self.preparation_pose[3:]).inv()).magnitude())
        print(f'回位偏差：位置 {position_error*1000:.1f} mm，'
              f'姿态 {np.degrees(angle_error):.2f}°', flush=True)
        obs = self._get_obs()
        info.update(position_error_m=position_error, angle_error_rad=angle_error,
                    actual_pose=self.currpos.tolist())
        self._episode_reset_completed = True
        return obs, info

    def refresh_observation(self):
        self._update_currpos()
        return self._get_obs()

    def compute_reward(self, obs):
        return False

    def _send_gripper_command(self, pos, mode='binary'):
        self.last_gripper_action = 0.
        self.last_gripper_command = None
        previous = self.last_gripper_act
        started = time.monotonic()
        super()._send_gripper_command(pos, mode)
        if self.last_gripper_act != previous:
            self.last_gripper_action = -1. if pos <= -.5 else 1.
            self.last_gripper_command = dict(action=self.last_gripper_action,
                mono=started, ack_mono=time.monotonic())

    def _send_pos_command(self, pos):
        self.last_command = dict(target_pose=np.asarray(pos).tolist(), mono=time.monotonic())
        self.last_action = np.zeros(7, dtype=np.float32)
        self.last_action[:3] = (pos[:3] - self.currpos[:3]) / self.action_scale[0]
        self.last_action[6] = self.last_gripper_action
        if self.last_gripper_command is not None:
            self.last_command['gripper'] = self.last_gripper_command.copy()
        super()._send_pos_command(pos)
        self.last_command['ack_mono'] = time.monotonic()

    def check_observation_age(self, timing, decision):
        ages = dict(state=decision-timing['state_request_mono'],
                    **{key: decision-stamp for key, stamp in timing['camera_received_mono'].items()})
        limit = self.settings['max_observation_age_s']
        if max(ages.values()) > limit:
            detail = ', '.join(f'{key}={age:.3f}s' for key, age in ages.items())
            raise StaleObservation(f'Observation exceeds {limit:.3f}s: {detail}')


def make_environment(start, settings):
    from full_resolution_recorder import close_collection_resources
    env = InsertionEnv(start, settings)
    spacemouse = InsertionSpaceMouse(env, action_indices=list(range(7)))
    if not spacemouse.expert.device_opened:
        close_collection_resources(spacemouse)
        raise RuntimeError('SpaceMouse is not connected')
    base = env
    relative = RelativeFrame(spacemouse)
    euler = Quat2EulerWrapper(relative)
    flattened = SERLObsWrapper(euler, proprio_keys=TrainConfig.proprio_keys)
    chunked = ChunkingWrapper(flattened, obs_horizon=1, act_exec_horizon=None)
    env = PolicyImageResize(chunked, image_keys=TrainConfig.image_keys)

    def refresh_observation():
        base._update_currpos()
        obs = base._get_obs()
        relative.transform_matrix = construct_transform_matrix(obs['state']['tcp_pose'])
        obs = relative.transform_observation(obs)
        obs = flattened.observation(euler.observation(obs))
        chunked.current_obs.append(obs)
        return env.observation(stack_obs(chunked.current_obs))

    env.refresh_observation = refresh_observation
    env.spacemouse = spacemouse
    return env
