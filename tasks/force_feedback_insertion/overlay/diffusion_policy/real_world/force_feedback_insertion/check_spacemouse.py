"""Inspect the insertion SpaceMouse mapping without issuing robot commands."""
import argparse
import os
from pathlib import Path
import sys
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seconds', type=float, default=60)
    args = parser.parse_args()
    root = Path(os.environ.get('HIL_SERL_ROOT', '/home/cxl/hil-serl'))
    for name in ('examples', 'serl_robot_infra', 'serl_launcher'):
        sys.path.insert(0, str(root / name))
    os.environ.setdefault('JAX_PLATFORMS', 'cpu')
    import numpy as np
    import gymnasium as gym
    from experiments.ns_reward_insert.config import EnvConfig
    from force_dp.spacemouse import InsertionSpaceMouse

    class InputOnlyEnv(gym.Env):
        action_space = gym.spaces.Box(-1., 1., shape=(7,), dtype=np.float32)

    wrapper = InsertionSpaceMouse(InputOnlyEnv(), action_indices=list(range(7)))
    try:
        if not wrapper.expert.device_opened:
            raise RuntimeError('SpaceMouse is not connected')
        print('只读手柄，无机器人连接。依次推拉 X/Y/Z，再测试扭转、松手回零和两个按钮。')
        print('采集映射：[y, -x, z, -roll, -pitch, -yaw]；旋转尺度=0；左键关爪、右键开爪。')
        print('实际开闭爪请退出后运行 bash run.sh gripper：左键关闭，右键打开。')
        deadline = time.monotonic() + args.seconds
        while time.monotonic() < deadline:
            if not wrapper.expert.process.is_alive():
                raise RuntimeError('SpaceMouse reader stopped')
            action, active = wrapper.action(np.zeros(7, dtype=np.float32))
            clipped = np.clip(action, -1, 1)
            xyz = clipped[:3] * EnvConfig.ACTION_SCALE[0] * 1000
            rot = clipped[3:6] * EnvConfig.ACTION_SCALE[1]
            print(f'action={np.round(action[:6], 3)}  delta_mm={np.round(xyz, 2)} '
                  f'rot_rad={np.round(rot, 3)} buttons={wrapper.left, wrapper.right} '
                  f'gripper={clipped[6]:.0f}', flush=True)
            time.sleep(.1)
    except KeyboardInterrupt:
        pass
    finally:
        wrapper.expert.close()
        wrapper.expert.manager.shutdown()


if __name__ == '__main__':
    main()
