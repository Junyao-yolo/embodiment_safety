"""Return to the saved preparation pose with a world-Z sensor-stack offset."""
import argparse
import json
import math
import time
from pathlib import Path
import numpy as np
import requests
from scipy.spatial.transform import Rotation, Slerp

ROOT = Path(__file__).resolve().parent
URL = "http://127.0.0.2:5000/"
session = requests.Session()
session.trust_env = False

def post(endpoint, data=None):
    r = session.post(URL + endpoint, json=data, timeout=3)
    r.raise_for_status()
    return r

def state():
    return post("getstate").json()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    old = json.loads((ROOT.parent / "starts/ready01.json").read_text())
    target = np.array(old["pose"], dtype=float)
    target[2] += 0.0315
    initial = np.array(state()["pose"], dtype=float)
    if np.linalg.norm(initial[:3] - target[:3]) > 0.25:
        raise RuntimeError("Current pose is outside the preparation area.")
    clearance = max(initial[2], target[2]) + 0.04
    raised = initial.copy()
    raised[2] = clearance
    aligned = target.copy()
    aligned[2] = clearance
    waypoints = [raised, aligned, target]
    plan = dict(initial_pose=initial.tolist(), target_pose=target.tolist(),
                world_z_offset_m=0.0315, waypoints=[p.tolist() for p in waypoints],
                max_translation_speed_m_s=0.01, max_rotation_speed_rad_s=0.08)
    print(json.dumps(plan), flush=True)
    if not args.execute:
        return
    (ROOT / "return_reference_plan.json").write_text(json.dumps(plan, indent=2))
    previous = initial.copy()
    report = dict(plan, started_unix=time.time())
    try:
        for stage, goal in enumerate(waypoints, 1):
            distance = np.linalg.norm(goal[:3] - previous[:3])
            rotations = Rotation.from_quat(np.array([previous[3:], goal[3:]]))
            angle = (rotations[1] * rotations[0].inv()).magnitude()
            duration = max(2.0, 1.5 * distance / 0.01, 1.5 * angle / 0.08)
            count = math.ceil(duration * 10)
            slerp = Slerp([0, 1], rotations)
            print(json.dumps(dict(stage=stage, duration_s=count / 10)), flush=True)
            deadline = time.monotonic()
            for i in range(1, count + 1):
                actual = np.array(state()["pose"])
                if np.linalg.norm(actual[:3] - previous[:3]) > 0.03:
                    raise RuntimeError("Position tracking error exceeds 30 mm.")
                u = i / count
                blend = u * u * (3 - 2 * u)
                # The segment begins at its preceding waypoint.
                if i == 1:
                    segment_start = previous.copy()
                commanded = np.r_[segment_start[:3] + blend * (goal[:3] - segment_start[:3]),
                                   slerp(blend).as_quat()]
                post("pose", {"arr": commanded.tolist()})
                previous = commanded
                deadline += 0.1
                time.sleep(max(0, deadline - time.monotonic()))
        time.sleep(2)
        final = state()
        actual = np.array(final["pose"])
        report.update(final_state=final,
                      position_error_mm=float(np.linalg.norm(actual[:3] - target[:3]) * 1000),
                      orientation_error_deg=float((Rotation.from_quat(actual[3:]) *
                          Rotation.from_quat(target[3:]).inv()).magnitude() * 180 / np.pi),
                      finished_unix=time.time(), status="reference_command_completed")
        print(json.dumps(report), flush=True)
    except BaseException as exc:
        report.update(status="interrupted", error=str(exc), finished_unix=time.time())
        raise
    finally:
        (ROOT / "return_reference_result.json").write_text(json.dumps(report, indent=2))
        post("stopimp")
        print("External controller stopped for manual preparation-pose adjustment.", flush=True)

if __name__ == "__main__":
    main()
