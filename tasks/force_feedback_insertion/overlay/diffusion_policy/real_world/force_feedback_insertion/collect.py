#!/usr/bin/env python3
"""One manual collection interface: Enter=success, Esc=failure, one directory per run."""
import argparse
import copy
from datetime import datetime
import json
import os
from pathlib import Path
import pickle
import sys
import threading
import termios
import time
import uuid
from zoneinfo import ZoneInfo

import numpy as np

ROOT = Path(os.environ.get("HIL_SERL_ROOT", "/home/cxl/hil-serl"))
TASK = Path(__file__).resolve().parent
for path in (ROOT / "examples", ROOT / "serl_robot_infra", ROOT / "serl_launcher"):
    sys.path.insert(0, str(path))
os.environ.setdefault("DISPLAY", ":1")
os.environ.setdefault("XAUTHORITY", "/tmp/ns_reward_manual.xauth")
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

from full_resolution_recorder import FullResolutionRecorder, close_collection_resources
from force_dp.observation import StaleObservation


def now():
    return datetime.now(ZoneInfo("Asia/Shanghai"))


def atomic_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    os.replace(temp, path)


class ManualLabels:
    """Accept the first key press during an active episode; ignore reset/held keys."""
    def __init__(self):
        self.lock = threading.Lock()
        self.enabled = False
        self.pending = None
        self.held = set()

    def arm(self):
        with self.lock:
            self.pending = None
            self.enabled = True

    def disarm(self):
        with self.lock:
            self.enabled = False
            self.pending = None

    def press(self, key):
        name = str(key)
        label = {"Key.enter": "success", "Key.esc": "failure"}.get(name)
        if label is None:
            return
        with self.lock:
            if name in self.held:
                return
            self.held.add(name)
            if self.enabled:
                self.pending = label
                self.enabled = False

    def release(self, key):
        with self.lock:
            self.held.discard(str(key))

    def take(self):
        with self.lock:
            value, self.pending = self.pending, None
            return value


def label_trajectory(trajectory, label):
    if not trajectory or label not in ("success", "failure"):
        raise ValueError("A nonempty trajectory and explicit success/failure label are required")
    success = label == "success"
    last = trajectory[-1]
    last["rewards"] = float(success)
    last["dones"] = True
    last["masks"] = 0.0
    last["infos"].update(succeed=success, success=success, operator_label=label,
                         termination_reason="operator_enter" if success else "operator_escape")


class SessionStore:
    def __init__(self, data_root, config_path=TASK / "config.py"):
        token = now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8]
        self.root = Path(data_root).resolve() / "sessions" / token
        (self.root / "trajectories").mkdir(parents=True, exist_ok=False)
        self.manifest = dict(version=1, task="ns_reward_insert", session_id=token,
                             created_at=now().isoformat(), status="ready",
                             data_root=".", image_keys=["wrist_1", "wrist_2", "side_policy"],
                             policy_image_size=[128, 128], action_dimensions=7,
                             labels={"Enter": "success", "Esc": "failure"},
                             episodes=[], counts={"success": 0, "failure": 0})
        if config_path is not None:
            config = Path(config_path).read_bytes()
            (self.root / "config_snapshot.py").write_bytes(config)
        self.flush()

    def flush(self, status=None, error=None):
        if status is not None:
            self.manifest["status"] = status
        if error is not None:
            self.manifest["error"] = error
        self.manifest["updated_at"] = now().isoformat()
        atomic_json(self.root / "session.json", self.manifest)

    def save(self, trajectory, status, raw=None):
        index = len(self.manifest["episodes"]) + 1
        path = self.root / "trajectories" / f"episode_{index:04d}_{status}.pkl"
        temp = path.with_suffix(".tmp")
        with temp.open("xb") as f:
            pickle.dump(trajectory, f, protocol=pickle.HIGHEST_PROTOCOL)
            f.flush()
            os.fsync(f.fileno())
        if raw is not None:
            raw.finish(status, path)
        os.replace(temp, path)
        labeled = status in ("success", "failure")
        entry = dict(index=index, label=status if labeled else None, status=status,
                     steps=len(trajectory), path=str(path.relative_to(self.root)),
                     finished_at=now().isoformat())
        if 'last_reset' in self.manifest:
            entry['reset'] = copy.deepcopy(self.manifest['last_reset'])
        if raw is not None:
            entry["full_resolution"] = str(raw.directory.relative_to(self.root))
        self.manifest["episodes"].append(entry)
        kunwei = self.manifest.get("force_source") == "kunwei.KWR75.ethercat"
        if kunwei and status == "success":
            entry["force_quality"] = "pending_return"
            entry["preparation_force_check"] = copy.deepcopy(self.manifest["last_preparation_force_check"])
        elif labeled:
            self.manifest["counts"][status] += 1
        self.flush()
        return path


def ready_observation(env, force, raw, obs, raw_obs):
    base = env.unwrapped
    decision, wrench = force.snapshot(wait_s=.75)
    try:
        base.check_observation_age(base.observation_timing, decision)
    except StaleObservation as exc:
        print(f'缓存观测超时，重新读取状态和相机：{exc}', flush=True)
        obs = env.refresh_observation()
        raw_obs = raw.capture(base.latest_full_resolution_images,
                              base.latest_full_resolution_timestamps_ns)
        decision, wrench = force.snapshot(wait_s=.75)
        base.check_observation_age(base.observation_timing, decision)
    return obs, raw_obs, decision, wrench


def wait_for_operator(prompt):
    if sys.stdin.isatty():
        termios.tcflush(sys.stdin.fileno(), termios.TCIFLUSH)
    input(prompt)
    # Let the keyboard listener finish processing the confirmation key.
    time.sleep(.1)


def run_collection(env, labels, store, stop_after_failures=0, episodes=20, force=None):
    raw = None
    trajectory = []
    outcome = "completed"
    error = None
    base = env.unwrapped
    base.capture_full_resolution = True
    store.flush("running")
    try:
        while True:
            labels.disarm()
            obs, reset_info = env.reset()
            store.manifest['last_reset'] = {key: reset_info[key] for key in
                                           ('position_error_m', 'angle_error_rad', 'actual_pose')}
            store.flush('waiting_for_recording')
            wait_for_operator('回位指令已执行；确认机械臂已到准备位并停稳后，按 Enter 开始录制（Ctrl+C 退出）：')
            if store.manifest.get("force_source") == "kunwei.KWR75.ethercat":
                from force_dp.preparation_check import check_preparation
                while not check_preparation(env, force, store)["passed"]:
                    wait_for_operator("保持当前位姿；检查接触、线缆和夹爪状态后按 Enter 重新检查（不自动去皮；Ctrl+C 退出）：")
                if episodes and store.manifest["counts"]["success"] >= episodes:
                    print("成功示范及末次回位力检查均已完成。", flush=True)
                    break
            obs = env.refresh_observation()
            store.flush('running')
            # Reset-time keyboard events must never label the next trajectory.
            base.manual_success = base.terminate = base.force_success = False
            raw = FullResolutionRecorder(store.root)
            raw_obs = raw.capture(base.latest_full_resolution_images,
                                  base.latest_full_resolution_timestamps_ns)
            trajectory = []
            labels.arm()
            episode_start = time.monotonic()
            print(f"第 {len(store.manifest['episodes']) + 1} 条：Enter=成功，Esc=失败；Ctrl+C=停止采集。", flush=True)
            ended = False
            waiting_printed = False
            pending = None
            while True:
                pending = pending or labels.take()
                if pending is not None and trajectory:
                    labels.disarm()
                    label_trajectory(trajectory, pending)
                    path = store.save(trajectory, pending, raw)
                    trajectory, raw = [], None
                    print(f"已保存 {pending}：{path}", flush=True)
                    print("本会话合格计数：" + json.dumps(store.manifest["counts"], ensure_ascii=False), flush=True)
                    if store.manifest.get("force_source") == "kunwei.KWR75.ethercat" and pending == "success":
                        print("本条成功已保存；回位静态力检查通过后计入训练示范。", flush=True)
                    break
                if ended:
                    if not waiting_printed:
                        print("本条已到回合上限/结束状态，停止继续发动作；请 Enter 标成功或 Esc 标失败。", flush=True)
                        waiting_printed = True
                    time.sleep(0.05)
                    continue
                action = np.zeros(env.action_space.shape, dtype=np.float32)
                if not env.spacemouse.expert.process.is_alive():
                    raise RuntimeError("SpaceMouse reader stopped")
                obs, raw_obs, decision, wrench = ready_observation(env, force, raw, obs, raw_obs)
                source_obs = copy.deepcopy(base.policy_observation)
                source_timing = copy.deepcopy(base.observation_timing)
                next_obs, reward, done, truncated, info = env.step(action)
                info.update(decision_mono=decision, force_history=wrench,
                            timing=source_timing, policy_observation=source_obs,
                            base_action=base.last_action.copy(),
                            command=copy.deepcopy(base.last_command),
                            elapsed_s=time.monotonic() - episode_start,
                            group=store.manifest['group'], condition=store.manifest['condition'])
                raw_next = raw.capture(base.latest_full_resolution_images,
                                       base.latest_full_resolution_timestamps_ns)
                info = copy.deepcopy(info)
                info["session_id"] = store.manifest["session_id"]
                info["full_resolution"] = dict(path_base="demo_data",
                                                observations=raw_obs, next_observations=raw_next)
                executed = info.get("intervene_action", info.get("executed_action", action))
                trajectory.append(copy.deepcopy(dict(observations=obs, actions=executed,
                    next_observations=next_obs, rewards=reward, masks=1.0-float(done),
                    dones=bool(done), infos=info)))
                obs, raw_obs = next_obs, raw_next
                ended = bool(done or truncated)
            counts = store.manifest["counts"]
            if stop_after_failures and counts["failure"] >= stop_after_failures:
                break
            if episodes and counts["success"] >= episodes:
                break
            store.flush('waiting_for_next')
            wait_for_operator('本条已保存，等待下一条；放稳插头、松开 SpaceMouse 后按 Enter 开爪并回位（Ctrl+C 退出）：')
    except KeyboardInterrupt:
        outcome = "interrupted"
        print("已停止采集；保留未完成片段，不计为成功或失败。", flush=True)
    except BaseException as exc:
        outcome, error = "error", repr(exc)
        raise
    finally:
        labels.disarm()
        try:
            if trajectory:
                store.save(trajectory, outcome if outcome != "completed" else "interrupted", raw)
                raw = None
            elif raw is not None:
                raw.finish(outcome)
                raw = None
        finally:
            store.flush(outcome, error)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stop-after-failures", type=int, default=0,
                        help="Stop after this many newly labeled failures; successes are also saved")
    parser.add_argument("--episodes", type=int, default=20, help="Target number of successful demonstrations")
    parser.add_argument("--output-root", type=Path, default=TASK / "data")
    parser.add_argument("--start", type=Path, required=True)
    parser.add_argument("--group", required=True)
    parser.add_argument("--condition", choices=["normal", "lateral"], default="normal")
    parser.add_argument("--settings", type=Path, default=TASK / "settings.json")
    args = parser.parse_args()
    if min(args.stop_after_failures, args.episodes) < 0:
        parser.error("Counts must be nonnegative; 0 means no quota")
    from force_dp.force import ForceStream
    from force_dp.hardware import make_environment, EnvConfig
    import experiments.ns_reward_insert.config as original_config
    start = json.loads(args.start.read_text())
    settings = json.loads(args.settings.read_text())
    store = SessionStore(args.output_root, config_path=Path(original_config.__file__))
    force_log = store.root / 'force.jsonl'
    store.manifest.update(task="force_dp_insertion", purpose="demonstration", group=args.group, condition=args.condition,
                          start=start, settings=settings, force_log='force.jsonl',
                          force_source=settings.get('force_source', 'franka.K_F_ext_hat_K'),
                          force_frame=settings.get('force_frame', 'stiffness_K'),
                          force_tare='fixed_preparation_pose' if settings.get('force_baseline') else 'none',
                          force_units=settings.get('force_units', ['N']*3+['Nm']*3),
                          reward_source="operator_label", action_scale=EnvConfig.ACTION_SCALE.tolist(),
                          state_source="infos.policy_observation", action_source="infos.base_action")
    store.manifest.update(gripper_control='binary', reset_gripper='open')
    if settings.get("force_source") == "kunwei.KWR75.ethercat":
        store.manifest["success_count_semantics"] = "operator_success_with_passed_pre_and_post_return_force_checks"
        store.manifest["force_baseline_snapshot"] = json.loads(Path(settings["force_baseline"]).read_text())
    store.manifest['spacemouse_translation_mapping'] = ['y', '-x', 'z']
    print(f"本次会话目录：{store.root}", flush=True)
    print("录制中 Enter=确认入座，Esc=失败；左键关爪、右键开爪。", flush=True)
    print("每条保存后回车确认下一条，再开爪回位；回位后再次回车确认才录制。", flush=True)
    print("沿用原控制参数，旋转保持锁定；三路训练图像和原始高清帧同步保存。", flush=True)
    if args.stop_after_failures:
        print(f"本次采满 {args.stop_after_failures} 条失败后停止；中途成功也保存。", flush=True)
    store.manifest["stop_after_failures"] = args.stop_after_failures
    store.manifest["episode_limit"] = args.episodes
    store.flush()
    try:
        input("放稳充电器并松开 SpaceMouse，按 Enter 连接设备、打开夹爪并回准备位：")
    except KeyboardInterrupt:
        store.flush("cancelled")
        print("\n已取消启动。", flush=True)
        return
    from pynput import keyboard
    labels, env, listener, force = ManualLabels(), None, None, None
    try:
        force = ForceStream.start(force_log, settings)
        env = make_environment(start, settings)
        store.manifest["compliance"] = dict(env.unwrapped.config.COMPLIANCE_PARAM)
        store.manifest["cameras"] = dict(env.unwrapped.config.REALSENSE_CAMERAS)
        store.manifest['workspace_xyz_m'] = dict(
            low=env.unwrapped.config.ABS_POSE_LIMIT_LOW[:3].tolist(),
            high=env.unwrapped.config.ABS_POSE_LIMIT_HIGH[:3].tolist())
        # Collection owns Enter/Esc. Stop environment hotkeys so there is one label source.
        for name in ("listener", "task_listener"):
            old = getattr(env.unwrapped, name, None)
            if old is not None:
                old.stop()
                old.join(timeout=1)
        listener = keyboard.Listener(on_press=labels.press, on_release=labels.release)
        listener.start()
        run_collection(env, labels, store, args.stop_after_failures, args.episodes, force)
    except BaseException as exc:
        store.flush("error", repr(exc))
        raise
    finally:
        if listener is not None:
            listener.stop()
        if env is not None:
            close_collection_resources(env)
        if force is not None:
            force.close()


if __name__ == "__main__":
    main()


