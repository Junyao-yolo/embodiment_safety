"""Save the manually positioned robot state without issuing motion commands."""
import argparse
import json
from pathlib import Path
import time
import urllib.request


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--url', default='http://127.0.0.2:5000/')
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    before = time.monotonic()
    req = urllib.request.Request(args.url.rstrip('/') + '/getstate', data=b'', method='POST')
    with urllib.request.urlopen(req, timeout=5) as response:
        state = json.load(response)
    pose = state['pose']
    if len(pose) != 7:
        raise ValueError('Expected xyz + quaternion xyzw')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as f:
        json.dump(dict(server_url=args.url, pose=pose, state=state,
                       request_mono=before, received_mono=time.monotonic(),
                       unix=time.time(), pose_format='xyz_m_quaternion_xyzw'), f, indent=2)
    print(args.output)


if __name__ == '__main__':
    main()
