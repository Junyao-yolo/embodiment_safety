"""Run a fixed batch of normal-alignment trials with a frozen checkpoint."""
import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys
import termios

TASK = Path(__file__).resolve().parent
CHECKPOINT = TASK/'runs/A_seed0/checkpoints/epoch=0071-val_loss=0.030655.ckpt'
STAGES = {'0': 'unknown', '1': 'not_grasped', '2': 'not_aligned', '3': 'not_seated'}


def finished_session(root, index):
    found = None
    for path in sorted((root/f'trial_{index:02d}'/'sessions').glob('*/session.json')):
        meta = json.loads(path.read_text())
        if 'test_started_mono' in meta and meta['status'] in ('completed', 'error', 'interrupted', 'cancelled'):
            found = path, meta
    return found


def annotate_stage(path, meta):
    if 'success_grade' in meta and 'operator_stage' in meta:
        return
    if sys.stdin.isatty():
        termios.tcflush(sys.stdin.fileno(), termios.TCIFLUSH)
    while True:
        answer = input('本条结果：A=完全入座；B=已插入但未完全入座；失败选 1=未抓稳、2=未对准、3=未插入、0=不确定。输入并回车：').strip().upper()
        if answer in ('A', 'B') or answer in STAGES:
            apply_assessment(meta, answer)
            break
        print('请输入 A、B、0、1、2 或 3。', flush=True)
    save_assessment(path, meta)


def apply_assessment(meta, answer):
    if answer not in ('A', 'B') and answer not in STAGES:
        raise ValueError('Unknown operator assessment')
    meta.setdefault('recorded_outcome', meta['outcome'])
    success = answer in ('A', 'B')
    assisted = meta['intervention_count'] > 0
    meta.update(success_grade=answer if success else None,
                fully_seated=answer == 'A', insertion_success=success,
                autonomous_success=success and not assisted,
                assisted_success=success and assisted,
                operator_stage=('seated' if answer == 'A' else 'inserted_not_seated') if success else STAGES[answer])
    if success or meta['recorded_outcome'] not in ('aborted', 'error', 'timeout_failure'):
        meta['outcome'] = ('assisted_' if assisted else 'autonomous_') + ('success' if success else 'failure')
    else:
        meta['outcome'] = meta['recorded_outcome']


def save_assessment(path, meta):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(meta, indent=2, ensure_ascii=False)+'\n')
    temporary.replace(path)


def included_sessions(root):
    path = root/'included_sessions.json'
    return [Path(p) for p in json.loads(path.read_text())] if path.exists() else []


def run_evaluation(command):
    process = subprocess.Popen(command)
    try:
        return process.wait()
    except KeyboardInterrupt:
        print('\n正在等待当前测试保存数据并关闭采集；请勿再次按 Ctrl+C。', flush=True)
        process.wait()
        return 130


def summary(root, total=5, batch_size=5, checkpoint=CHECKPOINT):
    trials = []
    excluded = []
    for path in sorted(root.glob('trial_*/sessions/*/session.json')):
        meta = json.loads(path.read_text())
        if meta['status'] == 'excluded':
            excluded.append(dict(session_id=meta['session_id'], session_path=str(path.parent.resolve()),
                                 reason=meta.get('exclusion_reason', 'operator_requested')))
    included = included_sessions(root)
    results = [(p, json.loads(p.read_text()), 'original_five', None) for p in included]
    for index in range(1, total-len(included)+1):
        result = finished_session(root, index)
        if result is not None:
            results.append((*result, 'control_step_history', index))
    for offset, (path, meta, source, local_trial) in enumerate(results):
        index = offset+1 if local_trial is None else len(included)+local_trial
        trials.append(dict(trial=index, batch=(index-1)//batch_size+1,
            source_group=source, local_trial=local_trial,
            gripper_command_mode=meta.get('gripper_command_mode', 'button_edge'),
            session_id=meta['session_id'], session_path=str(path.parent.resolve()),
            autonomous_success=meta['autonomous_success'], assisted_success=meta['assisted_success'],
            intervention_count=meta['intervention_count'], outcome=meta['outcome'],
            recorded_outcome=meta.get('recorded_outcome', meta['outcome']),
            success_grade=meta.get('success_grade'), fully_seated=meta.get('success_grade') == 'A',
            operator_stage=meta.get('operator_stage', 'unlabeled')))
    def counts(rows):
        return dict(completed_trials=len(rows),
                    autonomous_successes=sum(t['autonomous_success'] for t in rows),
                    assisted_successes=sum(t['assisted_success'] for t in rows),
                    grade_A_successes=sum(t['success_grade'] == 'A' for t in rows),
                    grade_B_successes=sum(t['success_grade'] == 'B' for t in rows),
                    autonomous_grade_A=sum(t['success_grade'] == 'A' and t['autonomous_success'] for t in rows),
                    autonomous_grade_B=sum(t['success_grade'] == 'B' and t['autonomous_success'] for t in rows),
                    assisted_grade_A=sum(t['success_grade'] == 'A' and t['assisted_success'] for t in rows),
                    assisted_grade_B=sum(t['success_grade'] == 'B' and t['assisted_success'] for t in rows),
                    failures=sum(t['outcome'].endswith('failure') for t in rows),
                    aborted=sum(t['outcome'] == 'aborted' for t in rows),
                    errors=sum(t['outcome'] == 'error' for t in rows),
                    stage_counts=dict(Counter(t['operator_stage'] for t in rows)))
    result = dict(planned_trials=total, batch_size=batch_size, checkpoint=str(checkpoint), trials=trials, **counts(trials),
                  excluded_trials=excluded, excluded_count=len(excluded),
                  included_trials=len(included), remaining_trials=total-len(trials),
                  success_definitions={'A': 'fully_seated', 'B': 'inserted_not_fully_seated'},
                  source_groups={source: counts([t for t in trials if t['source_group'] == source])
                                 for source in dict.fromkeys(t['source_group'] for t in trials)},
                  control_groups={mode: counts([t for t in trials if t['gripper_command_mode'] == mode])
                                  for mode in dict.fromkeys(t['gripper_command_mode'] for t in trials)},
                  batches=[dict(batch=b, **counts([t for t in trials if t['batch'] == b]))
                           for b in range(1, (total+batch_size-1)//batch_size+1)])
    (root/'summary.json').write_text(json.dumps(result, indent=2)+'\n')
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--start', type=Path, required=True)
    p.add_argument('--socket', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path, default=CHECKPOINT)
    p.add_argument('--settings', type=Path, default=TASK/'settings.json')
    p.add_argument('--phase', choices=['development', 'test'], default='development')
    p.add_argument('--configuration-prefix', default='dev_normal')
    p.add_argument('--rollout-seed-start', type=int, default=0)
    p.add_argument('--trials', type=int, default=5)
    p.add_argument('--batch-size', type=int, default=5)
    p.add_argument('--model-trials', type=int)
    p.add_argument('--trial-offset', type=int, default=0)
    p.add_argument('--output-root', type=Path)
    args = p.parse_args()
    if args.trials <= 0 or args.batch_size <= 0:
        p.error('Trial count and batch size must be positive')
    if args.output_root is None:
        args.output_root = TASK/'evaluation'/('normal5' if args.trials == 5 else f'normal{args.trials}_control_history_v1')
    args.output_root.mkdir(parents=True, exist_ok=True)
    previous = args.output_root/'summary.json'
    if previous.exists():
        prior = json.loads(previous.read_text())
        if Path(prior['checkpoint']).resolve() != args.checkpoint.resolve():
            raise ValueError('Use a new output directory when changing the checkpoint')
        if prior['planned_trials'] != args.trials or prior.get('batch_size', 5) != args.batch_size:
            raise ValueError('Use a new output directory when changing the trial count or batch size')
    state = summary(args.output_root, args.trials, args.batch_size, args.checkpoint.resolve())
    included = len(included_sessions(args.output_root))
    try:
        for index in range(1, args.trials-included+1):
            result = finished_session(args.output_root, index)
            if result is not None:
                annotate_stage(*result)
                continue
            global_index = included+index
            batch = (global_index-1)//args.batch_size+1
            if args.model_trials is not None:
                print(f'本模型第 {args.trial_offset+global_index}/{args.model_trials} 条；本组第 {global_index}/{args.trials} 条。', flush=True)
            print('请重新摆放物体；回车确认开爪回位，停稳后再次回车开始。', flush=True)
            code = run_evaluation([sys.executable, str(TASK/'evaluate.py'),
                '--start', str(args.start.resolve()), '--socket', str(args.socket),
                '--expected-checkpoint', str(args.checkpoint.resolve()),
                '--settings', str(args.settings.resolve()),
                '--phase', args.phase, '--configuration', f'{args.configuration_prefix}_b{batch:02d}_t{global_index:02d}', '--condition', 'normal',
                '--rollout-seed', str(args.rollout_seed_start+index-1), '--timeout-s', '60', '--max-conditioning-age-s', '.75',
                '--output-root', str((args.output_root/f'trial_{index:02d}').resolve())])
            result = finished_session(args.output_root, index)
            state = summary(args.output_root, args.trials, args.batch_size, args.checkpoint.resolve())
            if result is not None and code == 0:
                annotate_stage(*result)
                state = summary(args.output_root, args.trials, args.batch_size, args.checkpoint.resolve())
            if code or result is None:
                print('测试已停止；重新运行会保留已经开始并结束的测试，从下一未完成条目继续。', flush=True)
                return 1
    except KeyboardInterrupt:
        summary(args.output_root, args.trials, args.batch_size, args.checkpoint.resolve())
        print('\n测试已中止，已有记录保留。', flush=True)
        return 130
    state = summary(args.output_root, args.trials, args.batch_size, args.checkpoint.resolve())
    print(json.dumps(state, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
