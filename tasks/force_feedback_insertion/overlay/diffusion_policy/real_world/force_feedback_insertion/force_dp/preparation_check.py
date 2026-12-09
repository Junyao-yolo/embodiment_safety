"""Check static force repeatability at the preparation pose without changing tare."""
import copy
import json
import time
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from force_dp.force import KUNWEI_SOURCE

AXES = ("Fx", "Fy", "Fz", "Mx", "My", "Mz")

def evaluate(samples, robot_states, reference, start, config, finished_mono):
    reasons = []
    report = dict(passed=False, reasons=reasons, samples=len(samples), units=["count"]*6,
                  threshold_status="provisional_static_noise_based",
                  baseline_changed=False)
    if len(samples) < config["min_samples"]:
        reasons.append("insufficient_force_samples")
        return report
    raw = np.asarray([s["raw"] for s in samples], dtype=float)
    if raw.shape != (len(samples), 6) or not np.isfinite(raw).all():
        reasons.append("invalid_force_values")
        return report
    stamps = np.asarray([s["mono"] for s in samples])
    dt = np.diff(stamps)
    if np.any(dt <= 0) or np.any(dt > .15):
        reasons.append("force_timestamp_gap")
    if finished_mono-stamps[-1] > .15:
        reasons.append("force_stale")
    if any(s["received_mono"] < s["mono"] or s["received_mono"] > finished_mono for s in samples):
        reasons.append("force_timestamp_invalid")
    if samples[-1]["bad"] != samples[0]["bad"]:
        reasons.append("force_communication_error")
    bias = np.asarray(reference["mean_raw"], dtype=float)
    noise = np.asarray(reference["std_raw"], dtype=float)
    if np.any(noise <= 0):
        raise ValueError("Reference noise must be nonzero on each axis")
    limit = np.asarray(config.get("mean_offset_limit_counts", config["mean_sigma_multiplier"]*noise), dtype=float)
    mean, std = raw.mean(axis=0), raw.std(axis=0)
    delta = mean-bias
    quarter = max(1, len(raw)//4)
    trend = raw[-quarter:].mean(axis=0)-raw[:quarter].mean(axis=0)
    warning_limit = config.get("mean_warning_sigma_multiplier", config["mean_sigma_multiplier"])*noise
    warning_axes = np.asarray(AXES)[np.abs(delta) > warning_limit].tolist()
    report["warnings"] = ["force_mean_offset:" + ",".join(warning_axes)] if warning_axes else []
    report["mean_warning_limit_counts"] = warning_limit.tolist()
    shifted = np.abs(delta) > limit
    noisy = std > config["std_ratio_limit"]*noise
    trend_limit = config.get("trend_sigma_multiplier", config["mean_sigma_multiplier"])*noise
    changing = np.abs(trend) > trend_limit
    spikes = np.any(np.abs(raw-np.median(raw,axis=0)) > 10*noise,axis=1)
    if shifted.any():
        reasons.append("force_mean_offset:" + ",".join(np.asarray(AXES)[shifted]))
    if noisy.any():
        reasons.append("force_noise_increase:" + ",".join(np.asarray(AXES)[noisy]))
    if changing.any():
        reasons.append("force_changes_during_check:" + ",".join(np.asarray(AXES)[changing]))
    if spikes.any():
        reasons.append("force_static_spike")
    if np.all(raw == raw[0]):
        reasons.append("force_stream_constant")
    report.update(mean_raw=mean.tolist(),std_raw=std.tolist(),mean_offset_counts=delta.tolist(),
        mean_offset_limit_counts=limit.tolist(),std_limit_counts=(config["std_ratio_limit"]*noise).tolist(),
        window_mean_change_counts=trend.tolist(),window_mean_change_limit_counts=trend_limit.tolist(),static_spike_candidates=int(spikes.sum()),
        maximum_sample_gap_s=float(dt.max()),latest_force_age_s=float(finished_mono-stamps[-1]),
        first_sample_mono=float(stamps[0]),last_sample_mono=float(stamps[-1]),
        first_sequence=samples[0]["sequence"],last_sequence=samples[-1]["sequence"])
    if not robot_states:
        reasons.append("robot_state_missing")
        return report
    poses = np.asarray([s["pose"] for s in robot_states])
    rotations = Rotation.from_quat(poses[:,3:])
    ref_pose = np.asarray(start["pose"])
    reference_rotation = Rotation.from_quat(ref_pose[3:])
    position_error = np.linalg.norm(poses[:,:3]-ref_pose[:3],axis=1)*1000
    angle_error = np.degrees((rotations*reference_rotation.inv()).magnitude())
    movement = np.linalg.norm(poses[:,:3]-poses[0,:3],axis=1)*1000
    angle_movement = np.degrees((rotations*rotations[0].inv()).magnitude())
    widths = np.asarray([s["gripper_pos"] for s in robot_states])
    reference_width = start["state"]["gripper_pos"]
    width_error = np.abs(widths-reference_width)*1000
    if position_error.max() > config["position_error_limit_mm"]:
        reasons.append("preparation_position_error")
    if angle_error.max() > config["orientation_error_limit_deg"]:
        reasons.append("preparation_orientation_error")
    if movement.max() > config["position_motion_limit_mm"] or angle_movement.max() > config["rotation_motion_limit_deg"]:
        reasons.append("robot_not_stationary")
    if width_error.max() > config["gripper_width_error_limit_mm"]:
        reasons.append("gripper_state_differs_from_reference")
    report.update(maximum_position_error_mm=float(position_error.max()),
        maximum_orientation_error_deg=float(angle_error.max()),maximum_motion_mm=float(movement.max()),
        maximum_rotation_motion_deg=float(angle_movement.max()),
        maximum_gripper_width_error_mm=float(width_error.max()),final_pose=poses[-1].tolist())
    report["passed"] = not reasons
    return report

def measure_window(force, read_robot, reference, start, config):
    begin = time.monotonic()
    states = []
    while time.monotonic()-begin < config["window_s"]:
        if force.process is not None and force.process.poll() is not None:
            raise RuntimeError("Force recorder stopped during preparation check")
        force.poll()
        states.append(read_robot())
        time.sleep(.1)
    force.poll()
    finished = time.monotonic()
    samples = [copy.deepcopy(s) for s in force.samples if s["mono"] >= begin and s["received_mono"] <= finished]
    result = evaluate(samples, states, reference, start, config, finished)
    result.update(started_mono=begin,finished_mono=finished,unix=time.time(),robot_states=states)
    return result

def apply_return_result(manifest, report, path):
    """Qualify a pending success only on its first return check."""
    if not manifest["episodes"]:
        return
    episode = manifest["episodes"][-1]
    episode.setdefault("post_return_force_checks", []).append(path)
    if episode.get("force_quality") != "pending_return":
        return
    if report["passed"]:
        episode["force_quality"] = "qualified"
        episode["qualified_return_check"] = path
        manifest["counts"]["success"] += 1
    else:
        episode["force_quality"] = "excluded_return_check"
        episode["force_quality_reasons"] = report["reasons"]

def _check_preparation_once(env, force, store):
    if force.source != KUNWEI_SOURCE:
        return None
    settings = store.manifest["settings"]
    config = settings["preparation_force_check"]
    reference_path = Path(settings["force_baseline"])
    reference = json.loads(reference_path.read_text())
    base = env.unwrapped
    def read_robot():
        base._update_currpos()
        return dict(mono=time.monotonic(),pose=base.currpos.tolist(),
                    gripper_pos=float(base.curr_gripper_pos))
    print(f"准备位静态力检查 {config['window_s']:.0f} 秒：保持悬空、无人触碰、松开 SpaceMouse。",flush=True)
    report = measure_window(force, read_robot, reference, store.manifest["start"], config)
    report["baseline_path"] = str(reference_path)
    checks = store.manifest.setdefault("preparation_force_checks", [])
    path = store.root / "preparation_checks" / f"check_{len(checks)+1:04d}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    report_path = str(path.relative_to(store.root))
    report["path"] = report_path
    checks.append(dict(path=report_path,passed=report["passed"],unix=report["unix"]))
    store.manifest["last_preparation_force_check"] = dict(path=str(path.relative_to(store.root)),
        passed=report["passed"],mean_offset_counts=report.get("mean_offset_counts"))
    store.flush("waiting_for_recording" if report["passed"] else "waiting_for_force_baseline")
    if "mean_offset_counts" in report:
        print("六轴均值偏差（计数）："+", ".join(f"{a}={v:+.1f}" for a,v in zip(AXES,report["mean_offset_counts"])),flush=True)
        print("各轴允许绝对偏差（计数）："+", ".join(f"{v:.1f}" for v in report["mean_offset_limit_counts"]),flush=True)
    if report.get("warnings"):
        print("静态偏移预警（已记录，不自动去皮）：" + "; ".join(report["warnings"]), flush=True)
    print("静态检查通过。" if report["passed"] else "暂不录制："+ "; ".join(report["reasons"]),flush=True)
    return report

def restore_preparation_joints(start, directory, force):
    """Run the saved-joint controller while continuing to consume force samples."""
    import shlex
    import subprocess
    import sys
    directory.mkdir(parents=True, exist_ok=True)
    start_path = directory / "start.json"
    start_path.write_text(json.dumps(start, indent=2)+"\n")
    script = Path(__file__).with_name("joint_return.py")
    command = ("source /opt/ros/noetic/setup.bash && "
               "source /home/cxl/catkin_ws/devel/setup.bash && exec " +
               shlex.join([sys.executable, str(script), "--start", str(start_path),
                           "--output", str(directory)]))
    with (directory / "controller.log").open("w") as log:
        process = subprocess.Popen(["bash", "-lc", command], stdout=log, stderr=subprocess.STDOUT)
        try:
            begin = time.monotonic()
            while process.poll() is None:
                force.poll()
                if time.monotonic()-begin > 60:
                    raise RuntimeError("Saved-joint return timed out; inspect controller.log")
                time.sleep(.05)
            if process.returncode:
                raise RuntimeError("Saved-joint return failed; inspect " + str(directory/"controller.log"))
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=15)
    return json.loads((directory/"result.json").read_text())

def check_preparation(env, force, store):
    """Check once, restore preparation joints for pose or force offset, then recheck."""
    if force.source != KUNWEI_SOURCE:
        return None
    first = _check_preparation_once(env, force, store)
    report = first
    reasons = first["reasons"]
    recoverable = bool(reasons) and all(
        r.startswith("force_mean_offset:") or r in ("preparation_orientation_error", "preparation_position_error")
        for r in reasons)
    if recoverable:
        directory = store.root / "joint_returns" / Path(first["path"]).stem
        print("准备位力偏移或位姿超限：自动恢复保存的七个关节角和末端位姿，请勿触碰机械臂。", flush=True)
        store.flush("restoring_preparation_joints")
        if store.manifest["episodes"]:
            store.manifest["episodes"][-1].setdefault("post_return_force_checks", []).append(first["path"])
        try:
            restore_preparation_joints(store.manifest["start"], directory, force)
        except RuntimeError as exc:
            first["recovery_error"] = str(exc)
            print("自动复位未完成：" + str(exc), flush=True)
        else:
            report = _check_preparation_once(env, force, store)
            report["recovery_from_check"] = first["path"]
            print("自动复位后复查通过。" if report["passed"] else
                  "自动复位后仍未通过检查；保持等待，不连续重复回位。", flush=True)
        report["joint_return_directory"] = str(directory.relative_to(store.root))
        (store.root/report["path"]).write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n")
    apply_return_result(store.manifest, report, report["path"])
    store.flush("waiting_for_recording" if report["passed"] else "waiting_for_force_baseline")
    return report
