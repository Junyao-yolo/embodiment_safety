"""Collect 20 successful demonstrations with a whole-group 16/4 split."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

TASK = Path(__file__).resolve().parent


def success_count(sessions):
    return sum(json.loads((p/'session.json').read_text())['counts']['success']
               for p in sessions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--start', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, default=TASK/'data/formal20')
    parser.add_argument('--include-session', type=Path, nargs='*', default=[])
    parser.add_argument('--settings', type=Path, default=TASK/'settings.json')
    parser.add_argument('--group-prefix', default='formal20')
    args = parser.parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    manifest = args.output_root/'batch.json'
    if manifest.exists():
        seeds = [Path(p) for p in json.loads(manifest.read_text())['included_training_sessions']]
        if args.include_session and [p.resolve() for p in args.include_session] != seeds:
            raise ValueError('Included training sessions differ from this batch')
    else:
        seeds = [p.resolve() for p in args.include_session]
    if len(set(seeds)) != len(seeds):
        raise ValueError('A session was included more than once')

    def snapshot():
        train = seeds + [p.parent for p in sorted((args.output_root/'train/sessions').glob('*/session.json'))]
        val = [p.parent for p in sorted((args.output_root/'validation/sessions').glob('*/session.json'))]
        counts = dict(train=success_count(train), val=success_count(val))
        state = dict(included_training_sessions=[str(p) for p in seeds],
                     train_sessions=[str(p.resolve()) for p in train],
                     validation_sessions=[str(p.resolve()) for p in val],
                     val_groups=[args.group_prefix+'_val'], counts=counts,
                     start=str(args.start.resolve()), settings=str(args.settings.resolve()))
        manifest.write_text(json.dumps(state, indent=2, ensure_ascii=False)+'\n')
        print(f'正式示范进度：{sum(counts.values())}/20；'
              f'训练 {counts["train"]}/16，验证 {counts["val"]}/4。', flush=True)
        return counts

    counts = snapshot()
    for split, target, directory, group in [('train', 16, 'train', args.group_prefix+'_train'),
                                            ('val', 4, 'validation', args.group_prefix+'_val')]:
        remaining = target-counts[split]
        if remaining < 0:
            raise ValueError(f'Too many {split} demonstrations in this batch')
        if remaining == 0:
            continue
        if split == 'val':
            print('训练示范已齐。请重新布置并确认独立验证配置，再在下一提示按 Enter 采最后 4 条。', flush=True)
        result = subprocess.run([sys.executable, str(TASK/'collect.py'),
            '--start', str(args.start.resolve()), '--group', group, '--condition', 'normal',
            '--settings', str(args.settings.resolve()),
            '--episodes', str(remaining), '--output-root', str((args.output_root/directory).resolve())])
        counts = snapshot()
        if result.returncode or counts[split] < target:
            print('本次采集已停止；重新运行同一命令会继续补齐剩余成功示范。', flush=True)
            return 1
    print(f'20 条成功示范已齐，训练/验证清单：{manifest}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
