"""Split Task2 rollouts using ring motion. Gripper width alone does not separate a miss from a closed-on-air grasp."""
import argparse
import json
from pathlib import Path

import numpy as np


def bucket(trial):
    report = json.loads((trial / "result.json").read_text())
    if report.get("full_task_completed"):
        return "完成", {}
    data = np.load(trial / "measurements.npz")
    policy = data["phase"] == "policy"
    ring = np.stack([data["ring_x"], data["ring_y"], data["ring_z"]], 1)[policy]
    origin = ring[0]
    lift = float((ring[:, 2] - origin[2]).max())
    planar = float(np.linalg.norm(ring[:, :2] - origin[:2], axis=1).max())
    tilt = data["ring_tilt_deg"][policy]
    tilt_span = float(tilt.max() - tilt.min())
    width = data["robot_joint_positions"][policy][:, 7:9].sum(1)
    measures = dict(
        max_lift_mm=round(lift * 1000, 2),
        max_planar_mm=round(planar * 1000, 2),
        tilt_span_deg=round(tilt_span, 2),
        min_gripper_width_mm=round(float(width.min()) * 1000, 2),
    )
    if lift >= 0.045:
        name = "抬起后未完成"
    elif planar >= 0.003 or lift >= 0.002 or tilt_span >= 15:
        name = "碰偏未抬起"
    else:
        name = "接近偏位"
    return name, measures


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval", type=Path, required=True)
    parser.add_argument("--steps", type=int, required=True)
    args = parser.parse_args()
    rows = []
    for trial in sorted(p for p in args.eval.glob("trial_*") if (p / "result.json").exists()):
        name, measures = bucket(trial)
        rows.append(dict(trial=trial.name, bucket=name, **measures))
    counts = {}
    for row in rows:
        counts[row["bucket"]] = counts.get(row["bucket"], 0) + 1
    out = dict(
        steps=args.steps,
        trials=len(rows),
        counts=counts,
        rule="抬起后未完成: 端子升高至少 45 mm 且装配未完成。碰偏未抬起: 平面位移至少 3 mm，或升高至少 2 mm，或倾角变化至少 15 度。其余记为接近偏位。夹爪宽度会在未接触时也收到 0，不能据此单独分成夹爪时机错误。",
        rows=rows,
    )
    destination = args.eval / "grasp_buckets.json"
    destination.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps({"steps": args.steps, "counts": counts, "file": str(destination)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
