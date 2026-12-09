"""Policy inputs shared by dataset conversion and inference."""
import numpy as np

CAMERAS = ('wrist_1', 'wrist_2', 'side_policy')
STATE_KEYS = ('tcp_pose', 'tcp_vel', 'gripper_pose')


class StaleObservation(RuntimeError):
    """An observation is too old to condition the next command."""


def observation_history(current, previous):
    """Pair the preceding control-step observation with the current observation."""
    return [current if previous is None else previous, current]


def state_vector(state):
    value = np.concatenate([np.asarray(state[k]).reshape(-1) for k in STATE_KEYS])
    if value.shape != (14,) or not np.isfinite(value).all():
        raise ValueError('Expected finite pose(7), velocity(6), gripper(1)')
    return value.astype(np.float32)


def policy_observation(obs, wrench_history, variant):
    import cv2
    result = {k: cv2.resize(obs['images'][k], (128, 128)).transpose(2, 0, 1)
              .astype(np.float32) / 255 for k in CAMERAS}
    result['state'] = state_vector(obs['state'])
    if variant == 'B':
        result['force_history'] = np.asarray(wrench_history['values'], dtype=np.float32).reshape(60)
    elif variant != 'A':
        raise ValueError(variant)
    return result
