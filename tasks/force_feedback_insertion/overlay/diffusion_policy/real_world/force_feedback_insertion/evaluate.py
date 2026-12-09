"""Run one frozen-DP insertion trial with independent operator seating labels."""
import argparse
import copy
from collections import deque
import json
from pathlib import Path
import socket
import select
import time

from collect import (SessionStore, ManualLabels, label_trajectory, close_collection_resources,
                     wait_for_operator, ready_observation)


class TrialControls(ManualLabels):
    def __init__(self):
        super().__init__()
        self.resume_requested = False

    def press(self, key):
        super().press(key)
        if (getattr(key, 'char', None) or '').lower() == 'p':
            with self.lock:
                name = str(key)
                if name not in self.held:
                    self.held.add(name)
                    if self.enabled:
                        self.resume_requested = True

    def take_resume(self):
        with self.lock:
            result, self.resume_requested = self.resume_requested, False
            return result


def conditioning_age(timing, now):
    return now - min(timing['state_request_mono'], *timing['camera_received_mono'].values())


def policy_gripper_action(action, last_target):
    """Send a binary gripper target only when it changes."""
    result = action.copy()
    target = -1 if result[6] <= -.5 else 1 if result[6] >= .5 else 0
    suppressed = target != 0 and target == last_target
    if suppressed:
        result[6] = 0.
    return result, suppressed


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--start', type=Path, required=True)
    p.add_argument('--socket', type=Path, required=True)
    p.add_argument('--expected-checkpoint', type=Path)
    p.add_argument('--configuration', required=True)
    p.add_argument('--phase', choices=['development', 'test'], required=True)
    p.add_argument('--condition', choices=['normal', 'lateral'], default='normal')
    p.add_argument('--rollout-seed', type=int, default=0)
    p.add_argument('--timeout-s', type=float, default=60.)
    p.add_argument('--max-conditioning-age-s', type=float, default=.75)
    p.add_argument('--settings', type=Path, default=Path(__file__).parent/'settings.json')
    p.add_argument('--output-root', type=Path, default=Path(__file__).parent/'evaluation')
    args = p.parse_args()
    if args.timeout_s <= 0 or args.max_conditioning_age_s <= 0:
        p.error('Time limits must be positive')
    import numpy as np
    from pynput import keyboard
    from full_resolution_recorder import FullResolutionRecorder
    from force_dp.hardware import InsertionEnv, EnvConfig, CameraStreamUnavailable, missing_cameras
    from force_dp.spacemouse import InsertionSpaceMouse
    from force_dp.force import ForceStream, SOURCE, KUNWEI_SOURCE
    from force_dp.observation import policy_observation, observation_history
    from force_dp.ipc import send, receive
    settings = json.loads(args.settings.read_text())
    start = json.loads(args.start.read_text())
    client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    client.settimeout(30)
    client.connect(str(args.socket))
    policy = receive(client)
    if args.expected_checkpoint is not None and Path(policy['checkpoint']).resolve() != args.expected_checkpoint.resolve():
        client.close()
        raise ValueError('Policy server is using a different checkpoint than this test batch')
    source = settings.get('force_source', SOURCE)
    if policy['collection']['force_source'] != source:
        raise ValueError('Checkpoint force source differs from the evaluation source')
    if policy['collection']['action_scale'] != EnvConfig.ACTION_SCALE.tolist() or policy['collection']['compliance'] != EnvConfig.COMPLIANCE_PARAM:
        raise ValueError('Evaluation control settings differ from training demonstrations')
    if source == KUNWEI_SOURCE:
        trained_settings = policy['collection']['settings']
        for key in ('force_units', 'force_frame', 'force_history_samples', 'force_raw_unit'):
            if settings[key] != trained_settings[key]:
                raise ValueError(f'Evaluation {key} differs from training')
        if Path(settings['force_baseline']).resolve() != Path(trained_settings['force_baseline']).resolve():
            raise ValueError('Evaluation must use the fixed training force baseline')
    store = SessionStore(args.output_root, config_path=None)
    store.manifest.update(task='force_dp_insertion', purpose='evaluation', phase=args.phase,
        configuration=args.configuration, group=args.configuration, condition=args.condition,
        start=start, settings=settings, policy=policy, rollout_seed=args.rollout_seed,
        force_source=source, force_frame=policy['collection']['force_frame'],
        force_units=policy['collection']['force_units'], force_tare=policy['collection']['force_tare'],
        force_log='force.jsonl',
        timeout_s=args.timeout_s, max_conditioning_age_s=args.max_conditioning_age_s,
        interventions=[], human_steps=0, policy_steps=0, autonomous_success=False, assisted_success=False,
        observation_history_source='previous_control_step_and_current_observation')
    print(policy, flush=True)
    print('本次使用冻结权重；Enter=结束并标为成功候选，Esc=失败，Ctrl+C=中止。批次保存后选择 A 完全入座或 B 已插入未完全入座。', flush=True)
    print('推动 SpaceMouse 或按夹爪按钮接管；松开后保持人工模式，按 P 交还 DP。', flush=True)
    labels, env, listener, force, raw = TrialControls(), None, None, None, None
    spacemouse = None
    trajectory, status, error = [], 'interrupted', None
    try:
        wait_for_operator('放稳充电器并确认回位路径后，按 Enter 开爪并回准备位：')
        while True:
            missing = missing_cameras(EnvConfig.REALSENSE_CAMERAS)
            if not missing:
                break
            store.manifest.setdefault('camera_connection_checks', []).append(
                dict(unix=time.time(), missing=missing))
            store.flush('waiting_for_cameras')
            print('未连接的相机：' + ', '.join(f'{name}（{serial}）' for name, serial in missing.items()), flush=True)
            wait_for_operator('重连相机、放稳充电器并确认回位路径后，按 Enter 重新检查并回位（Ctrl+C 退出）：')
        force = ForceStream.start(store.root/'force.jsonl', settings)
        env = InsertionEnv(start, settings)
        spacemouse = InsertionSpaceMouse(env, action_indices=list(range(7)))
        if not spacemouse.expert.device_opened:
            raise RuntimeError('SpaceMouse is not connected')
        for name in ('listener', 'task_listener'):
            old = getattr(env, name, None)
            if old is not None:
                old.stop()
                old.join(timeout=1)
        obs, reset_info = env.reset()
        store.manifest['reset'] = reset_info
        # Warm up inference before timing or issuing any policy motion.
        _, wrench = force.snapshot(wait_s=.75)
        current = policy_observation(obs, wrench, policy['variant'])
        send(client, dict(command='action', observations=observation_history(current, None)))
        response = receive(client)
        if 'error' in response:
            raise RuntimeError(response['error'])
        send(client, dict(command='reset', rollout_seed=args.rollout_seed))
        receive(client)
        store.flush('waiting_for_test')
        wait_for_operator('回位后请确认机械臂已到位、停稳且物体布置正确，按 Enter 开始 DP 测试（Ctrl+C 退出）：')
        if source == KUNWEI_SOURCE:
            from force_dp.preparation_check import check_preparation
            while not check_preparation(env, force, store)['passed']:
                wait_for_operator('准备位检查未通过；检查接触、线缆与夹爪状态后按 Enter 复查（Ctrl+C 退出）：')
        obs = env.refresh_observation()
        raw = FullResolutionRecorder(store.root)
        raw_obs = raw.capture(env.latest_full_resolution_images, env.latest_full_resolution_timestamps_ns)
        listener = keyboard.Listener(on_press=labels.press, on_release=labels.release)
        listener.start()
        labels.arm()
        started = time.monotonic()
        store.manifest['test_started_mono'] = started
        store.flush('running')
        print('DP 自动模式：推动 SpaceMouse 接管；Enter=成功，Esc=失败，Ctrl+C=中止。', flush=True)
        ended, pending, chunk_index = False, None, 0
        mode, resume_requested = 'policy', False
        queued, in_flight = deque(), None
        previous_observation, previous_stamp = None, None
        last_gripper_target = 1
        store.manifest.update(gripper_command_mode='policy_target_latched',
                              suppressed_gripper_commands=0)
        while True:
            pending = pending or labels.take()
            if not pending and time.monotonic()-started >= args.timeout_s:
                pending = 'failure'
                store.manifest['termination_reason'] = 'timeout'
                print('达到测试时间上限，停止发动作并记录超时失败。', flush=True)
            if pending:
                if trajectory:
                    label_trajectory(trajectory, pending)
                    if store.manifest.get('termination_reason') == 'timeout':
                        trajectory[-1]['infos']['termination_reason'] = 'timeout'
                        trajectory[-1]['infos'].pop('operator_label', None)
                    assisted = bool(store.manifest['interventions'])
                    store.manifest.update(autonomous_success=pending == 'success' and not assisted,
                                          assisted_success=pending == 'success' and assisted,
                                          outcome=('assisted_' if assisted else 'autonomous_') + pending)
                    store.save(trajectory, pending, raw)
                    trajectory, raw = [], None
                    status = 'completed'
                else:
                    status = 'cancelled'
                break
            if ended:
                time.sleep(.05)
                continue
            if not spacemouse.expert.process.is_alive():
                raise RuntimeError('SpaceMouse reader stopped')
            manual_action, active = spacemouse.action(np.zeros(7, dtype=np.float32))
            if active:
                resume_requested = False
                if mode == 'policy':
                    mode = 'human'
                    queued.clear()
                    store.manifest['interventions'].append(dict(
                        start_mono=time.monotonic(), start_elapsed_s=time.monotonic()-started,
                        first_step=len(trajectory), end_mono=None))
                    print('人工接管：DP 动作已丢弃；左键关爪、右键开爪，松开后保持人工模式。按 P 交还 DP。', flush=True)
            if labels.take_resume() and mode == 'human':
                if active:
                    print('请先松开 SpaceMouse，再按 P 交还 DP。', flush=True)
                else:
                    resume_requested = True

            if in_flight is not None and select.select([client], [], [], 0)[0]:
                response = receive(client)
                context, in_flight = in_flight, None
                if 'error' in response:
                    raise RuntimeError(response['error'])
                chunk = np.asarray(response['action'])
                if chunk.shape != (policy['n_action_steps'], 7) or not np.isfinite(chunk).all():
                    raise ValueError('Invalid policy action chunk')
                if mode == 'policy':
                    queued.extend((i, action, context, response['inference_s'])
                                  for i, action in enumerate(chunk))

            pending = pending or labels.take()
            if pending or time.monotonic()-started >= args.timeout_s:
                continue

            if mode == 'human' and resume_requested and in_flight is None:
                send(client, dict(command='reset', rollout_seed=args.rollout_seed))
                acknowledgement = receive(client)
                if not acknowledgement.get('ok'):
                    raise RuntimeError('Policy history reset failed')
                store.manifest['interventions'][-1]['end_mono'] = time.monotonic()
                mode, resume_requested = 'policy', False
                previous_observation, previous_stamp = None, None
                obs = env.refresh_observation()
                raw_obs = raw.capture(env.latest_full_resolution_images, env.latest_full_resolution_timestamps_ns)
                print('已交还 DP，从当前观测重新规划。', flush=True)

            if mode == 'policy' and not queued:
                if in_flight is None:
                    obs, raw_obs, decision, wrench = ready_observation(env, force, raw, obs, raw_obs)
                    chunk_index += 1
                    current = policy_observation(obs, wrench, policy['variant'])
                    stamp = env.observation_timing['state_request_mono']
                    in_flight = dict(decision=decision, timing=copy.deepcopy(env.observation_timing),
                                     chunk_index=chunk_index, requested=time.monotonic(),
                                     observation_mono=[stamp if previous_stamp is None else previous_stamp, stamp])
                    send(client, dict(command='action', observations=observation_history(current, previous_observation)))
                elif time.monotonic()-in_flight['requested'] > 30:
                    raise TimeoutError('Policy response timed out')
                time.sleep(.01)
                continue

            if mode == 'human':
                predicted, extra = manual_action, {}
                obs = env.refresh_observation()
                raw_obs = raw.capture(env.latest_full_resolution_images, env.latest_full_resolution_timestamps_ns)
            else:
                chunk_step, predicted, context, inference_s = queued.popleft()
                extra = dict(conditioning_mono=context['decision'], conditioning_timing=context['timing'],
                             observation_history_mono=context['observation_mono'],
                             inference_s=inference_s, chunk_index=context['chunk_index'], chunk_step=chunk_step)
                if chunk_step == 0:
                    obs = env.refresh_observation()
                    raw_obs = raw.capture(env.latest_full_resolution_images, env.latest_full_resolution_timestamps_ns)
            obs, raw_obs, now, current_force = ready_observation(env, force, raw, obs, raw_obs)
            pending = pending or labels.take()
            if pending or time.monotonic()-started >= args.timeout_s:
                continue
            if mode == 'policy':
                age = conditioning_age(context['timing'], now)
                extra['conditioning_age_s'] = age
                if age > args.max_conditioning_age_s:
                    queued.clear()
                    store.manifest.setdefault('expired_action_chunks', []).append(dict(
                        elapsed_s=time.monotonic()-started, conditioning_age_s=age,
                        inference_s=inference_s, chunk_index=context['chunk_index'],
                        chunk_step=chunk_step, executed=False))
                    print(f'观测年龄 {age:.3f}s 超过 {args.max_conditioning_age_s:.3f}s；丢弃过期动作，重新读取观测并规划。', flush=True)
                    continue
                # Check takeover again after camera/force reads, before sending a policy action.
                _, active = spacemouse.action(np.zeros(7, dtype=np.float32))
                if active:
                    mode = 'human'
                    queued.clear()
                    store.manifest['interventions'].append(dict(
                        start_mono=time.monotonic(), start_elapsed_s=time.monotonic()-started,
                        first_step=len(trajectory), end_mono=None))
                    print('人工接管：当前 DP 动作已丢弃，按 P 交还 DP。', flush=True)
                    continue
            pending = pending or labels.take()
            if pending or time.monotonic()-started >= args.timeout_s:
                continue
            timing = copy.deepcopy(env.observation_timing)
            source_obs = copy.deepcopy(obs)
            action = np.clip(np.asarray(predicted), -1., 1.)
            action[3:6] = 0.
            gripper_suppressed = False
            if mode == 'policy':
                action, gripper_suppressed = policy_gripper_action(action, last_gripper_target)
            next_obs, reward, done, truncated, info = env.step(action)
            if env.last_gripper_action:
                last_gripper_target = int(env.last_gripper_action)
            store.manifest['suppressed_gripper_commands'] += int(gripper_suppressed)
            info['gripper_command_suppressed'] = gripper_suppressed
            previous_observation = policy_observation(source_obs, current_force, policy['variant'])
            previous_stamp = timing['state_request_mono']
            raw_next = raw.capture(env.latest_full_resolution_images, env.latest_full_resolution_timestamps_ns)
            info.update(policy_observation=source_obs, base_action=env.last_action.copy(),
                command=copy.deepcopy(env.last_command), timing=timing, force_history=current_force,
                decision_mono=now, controller=mode, human_intervention=mode == 'human',
                predicted_action=np.asarray(predicted).copy() if mode == 'policy' else None,
                elapsed_s=time.monotonic()-started,
                full_resolution=dict(observations=raw_obs, next_observations=raw_next), **extra)
            trajectory.append(copy.deepcopy(dict(observations=obs, actions=env.last_action.copy(),
                next_observations=next_obs, rewards=0., dones=False, masks=1., infos=info)))
            store.manifest['human_steps' if mode == 'human' else 'policy_steps'] += 1
            obs, raw_obs = next_obs, raw_next
            ended = bool(done or truncated)
            if ended:
                print('已到回合上限，停止发动作；请确认入座结果。', flush=True)
    except KeyboardInterrupt:
        pass
    except BaseException as exc:
        status, error = 'error', repr(exc)
        http_response = getattr(exc, 'response', None)
        if http_response is not None:
            store.manifest['http_error'] = dict(url=http_response.url,
                status_code=http_response.status_code, body=http_response.text[:8000])
            print(f'设备接口错误 {http_response.status_code}: {http_response.text[:2000]}', flush=True)
        if isinstance(exc, CameraStreamUnavailable):
            store.manifest.update(termination_reason='camera_stream_timeout',
                                  failed_camera=exc.camera, failure_type='camera_timeout')
        raise
    finally:
        labels.disarm()
        if 'outcome' not in store.manifest:
            store.manifest['outcome'] = ('timeout_failure' if store.manifest.get('termination_reason') == 'timeout'
                                         else 'error' if status == 'error' else 'aborted')
        store.manifest['intervention_count'] = len(store.manifest['interventions'])
        if store.manifest['interventions'] and store.manifest['interventions'][-1]['end_mono'] is None:
            store.manifest['interventions'][-1]['end_mono'] = time.monotonic()
        try:
            if trajectory:
                store.save(trajectory, status, raw)
            elif raw is not None:
                raw.finish(status)
            store.flush(status, error)
        finally:
            if listener is not None:
                listener.stop()
            if env is not None:
                close_collection_resources(spacemouse if spacemouse is not None else env)
            if force is not None:
                force.close()
            client.close()
    print('TRIAL_SAVED', store.root, flush=True)


if __name__ == '__main__':
    main()
