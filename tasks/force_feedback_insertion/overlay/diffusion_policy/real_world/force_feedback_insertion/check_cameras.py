"""Preview the original three camera streams without connecting to the robot."""
import argparse
import json
import os
from pathlib import Path
import sys
import time


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config-only', action='store_true')
    p.add_argument('--output', type=Path, default=Path(__file__).parent / 'camera_preview')
    args = p.parse_args()
    root = Path(os.environ.get('HIL_SERL_ROOT', '/home/cxl/hil-serl'))
    for name in ('examples', 'serl_robot_infra', 'serl_launcher'):
        sys.path.insert(0, str(root / name))
    os.environ.setdefault('DISPLAY', ':1')
    os.environ.setdefault('XAUTHORITY', '/tmp/ns_reward_manual.xauth')
    os.environ.setdefault('JAX_PLATFORMS', 'cpu')
    from experiments.ns_reward_insert.config import EnvConfig
    print(json.dumps(EnvConfig.REALSENSE_CAMERAS, indent=2))
    if args.config_only:
        return
    import cv2
    from franka_env.camera.rs_capture import RSCapture
    cameras = {}
    policy_view = False
    try:
        for key, options in EnvConfig.REALSENSE_CAMERAS.items():
            cameras[key] = RSCapture(name=key, **options)
            cv2.namedWindow(key, cv2.WINDOW_NORMAL)
        print('三路独立窗口；P 切换原始/训练视野，S 保存截图，Esc/Q 关闭。', flush=True)
        while True:
            frames, stamps = {}, {}
            for key, camera in cameras.items():
                ok, frame = camera.read()
                if not ok:
                    raise RuntimeError(f'{key}: camera did not return a frame')
                frames[key], stamps[key] = frame.copy(), time.monotonic()
                crop = EnvConfig.IMAGE_CROP.get(key, lambda x: x)(frame)
                # The original pipeline first resizes to 224, then to 128 for the policy.
                view = cv2.resize(cv2.resize(crop, (224, 224)), (128, 128)) if policy_view else frame
                width = 640 if policy_view else 960
                view = cv2.resize(view, (width, round(view.shape[0] * width / view.shape[1])))
                serial = EnvConfig.REALSENSE_CAMERAS[key]['serial_number']
                label = f'{key}  {serial}  {"POLICY 128x128" if policy_view else "FULL"}'
                cv2.putText(view, label, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 255, 0), 2)
                cv2.imshow(key, view)
            key = cv2.waitKey(1) & 255
            if key in (27, ord('q')):
                break
            if key == ord('p'):
                policy_view = not policy_view
            if key == ord('s'):
                folder = args.output / str(time.time_ns())
                folder.mkdir(parents=True)
                for name, frame in frames.items():
                    if not cv2.imwrite(str(folder / f'{name}.png'), frame):
                        raise OSError(f'Cannot save {name}')
                (folder / 'cameras.json').write_text(json.dumps(dict(
                    cameras=EnvConfig.REALSENSE_CAMERAS, host_read_mono=stamps,
                    shape={k: list(v.shape) for k, v in frames.items()}), indent=2))
                print(folder, flush=True)
    finally:
        for camera in cameras.values():
            camera.close()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
