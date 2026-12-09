"""Operate the Franka gripper with SpaceMouse buttons before recording."""
import argparse
import os
from pathlib import Path
import sys
import time


def button_command(buttons):
    if len(buttons) > 0 and buttons[0]:
        return 'close_gripper'
    if len(buttons) > 1 and buttons[1]:
        return 'open_gripper'
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', default='http://127.0.0.2:5000/')
    args = parser.parse_args()
    root = Path(os.environ.get('HIL_SERL_ROOT', '/home/cxl/hil-serl'))
    sys.path.insert(0, str(root/'serl_robot_infra'))
    import requests
    from franka_env.spacemouse.spacemouse_expert import SpaceMouseExpert
    url = args.url.rstrip('/') + '/'
    state = requests.post(url+'getstate', timeout=5)
    state.raise_for_status()
    print(f'当前夹爪开度：{state.json()["gripper_pos"]*1000:.1f} mm', flush=True)
    expert = SpaceMouseExpert()
    try:
        if not expert.device_opened:
            raise RuntimeError('SpaceMouse is not connected')
        print('准备夹持：左键关闭，右键打开；松开按键后再按可再次操作。', flush=True)
        print('这里只控制夹爪，不发送机械臂位姿。夹好后 Ctrl+C 退出，再开始采集。', flush=True)
        previous = button_command(expert.get_action()[1])
        while True:
            if not expert.process.is_alive():
                raise RuntimeError('SpaceMouse reader stopped')
            command = button_command(expert.get_action()[1])
            if command is not None and command != previous:
                response = requests.post(url+command, timeout=15)
                response.raise_for_status()
                state = requests.post(url+'getstate', timeout=5)
                state.raise_for_status()
                label = '关闭' if command == 'close_gripper' else '打开'
                print(f'{label}命令完成，夹爪开度：{state.json()["gripper_pos"]*1000:.1f} mm', flush=True)
            previous = command
            time.sleep(.02)
    except KeyboardInterrupt:
        print('\n夹爪准备结束。', flush=True)
    finally:
        expert.close()
        expert.manager.shutdown()


if __name__ == '__main__':
    main()
