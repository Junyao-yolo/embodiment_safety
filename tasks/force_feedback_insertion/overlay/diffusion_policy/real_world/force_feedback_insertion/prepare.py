"""Convert successful trajectories with a shared, whole-group 16/4 split."""
import argparse
import json
from pathlib import Path
import pickle

import cv2
import numpy as np

from force_dp.observation import CAMERAS, state_vector
from force_dp.force import HISTORY, MAX_AGE


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sessions', type=Path, nargs='+', required=True)
    p.add_argument('--val-groups', nargs='+', required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    rows, groups = [], set()
    force_spec = None
    for session in args.sessions:
        meta = json.loads((session / 'session.json').read_text())
        if meta['purpose'] != 'demonstration':
            raise ValueError('Evaluation trials cannot be included in the training dataset')
        if meta['force_source'] not in ('franka.K_F_ext_hat_K', 'kunwei.KWR75.ethercat'):
            raise ValueError('Unknown force source')
        current_force_spec = dict(source=meta['force_source'],
            frame=meta.get('force_frame', 'stiffness_K'), tare=meta.get('force_tare', 'none'),
            units=meta.get('force_units', ['N']*3+['Nm']*3))
        if force_spec is None:
            force_spec = current_force_spec
        elif force_spec != current_force_spec:
            raise ValueError('Cannot mix force sources, frames or tare conventions')
        group = meta['group']
        groups.add(group)
        for episode in meta['episodes']:
            if episode['status'] == 'success':
                if meta['force_source'] == 'kunwei.KWR75.ethercat':
                    if episode.get('force_quality') != 'qualified':
                        continue
                    review = episode.get('force_quality_review')
                    paths = review['check_paths'] if review else [episode['preparation_force_check']['path'], episode.get('qualified_return_check', episode['post_return_force_checks'][0])]
                    for check_path in paths:
                        check = json.loads((session/check_path).read_text())
                        if not check['passed']:
                            raise ValueError('Qualified demonstration has a failed force baseline check')
                rows.append(dict(path=str((session / episode['path']).resolve()), group=group,
                    split='val' if group in args.val_groups else 'train', rows=episode['steps'],
                    condition=meta['condition'], settings=meta['settings'],
                    action_scale=meta['action_scale'], compliance=meta['compliance']))
    if len({r['path'] for r in rows}) != len(rows):
        raise ValueError('A trajectory was selected more than once')
    if not set(args.val_groups) <= groups:
        raise ValueError('Unknown validation group')
    counts = {s: sum(r['split'] == s for r in rows) for s in ('train', 'val')}
    if counts != dict(train=16, val=4):
        raise ValueError(f'Expected 16/4 successful episodes, got {counts}')
    def collection_settings(settings):
        return {key: value for key, value in settings.items() if key != 'preparation_force_check'}
    if any(collection_settings(r['settings']) != collection_settings(rows[0]['settings']) for r in rows):
        raise ValueError('Collection control settings differ')
    if any(r['action_scale'] != rows[0]['action_scale'] or r['compliance'] != rows[0]['compliance'] for r in rows):
        raise ValueError('Original action scale or compliance changed between collection groups')
    args.output.mkdir(parents=True, exist_ok=False)
    total = sum(r['rows'] for r in rows)
    shapes = dict(state=(14,), action=(7,), force_history=(60,),
                  **{key: (128, 128, 3) for key in CAMERAS})
    arrays = {k: np.lib.format.open_memmap(args.output / (k + '.npy'), mode='w+',
              dtype=np.uint8 if k in CAMERAS else np.float32, shape=(total, *shape))
              for k, shape in shapes.items()}
    offset = 0
    ages, periods, frame_ages, decision_periods = [], [], [], []
    for row in rows:
        with open(row['path'], 'rb') as f:
            trajectory = pickle.load(f)
        if len(trajectory) != row['rows'] or len(trajectory) < 2:
            raise ValueError('Trajectory length mismatch or empty demonstration')
        row['offset'] = offset
        last_decision = None
        for step in trajectory:
            info = step['infos']
            decision = info['decision_mono']
            force = info['force_history']
            stamps = np.asarray(force['mono'])
            receipt = np.asarray(force['received_mono'])
            values = np.asarray(force['values'])
            if values.shape != (HISTORY, 6) or not np.isfinite(values).all():
                raise ValueError('Invalid six-axis history')
            if np.any(stamps > decision) or np.any(receipt > decision):
                raise ValueError('Force observation contains future samples')
            if np.any(np.diff(stamps) <= 0) or np.any(np.diff(stamps) > MAX_AGE) or decision - stamps[-1] > MAX_AGE:
                raise ValueError('Stale or discontinuous force history')
            timing = info['timing']
            source_stamps = [timing['state_request_mono'], *timing['camera_received_mono'].values()]
            if any(t > decision or decision - t > row['settings']['max_observation_age_s'] for t in source_stamps):
                raise ValueError('Stale or future robot/camera observation')
            if info['command']['mono'] < decision:
                raise ValueError('Action precedes its observation')
            observation = info['policy_observation']
            arrays['state'][offset] = state_vector(observation['state'])
            action = np.asarray(info['base_action'])
            if action.shape != (7,) or not np.isfinite(action).all() or action[6] not in (-1., 0., 1.):
                raise ValueError('Invalid action or binary gripper command')
            arrays['action'][offset] = action
            arrays['force_history'][offset] = values.reshape(60)
            for key in CAMERAS:
                arrays[key][offset] = cv2.resize(observation['images'][key], (128, 128))
            ages.append(decision - stamps[-1])
            periods.extend(np.diff(stamps).tolist())
            frame_ages.extend(decision - t for t in source_stamps)
            if last_decision is not None:
                decision_periods.append(decision - last_decision)
            last_decision = decision
            offset += 1
    for array in arrays.values():
        array.flush()
    meta = dict(episodes=rows, rows=total, cameras=list(CAMERAS), split_counts=counts,
        force_history_samples=HISTORY, force_units=force_spec['units'],
        force_source=force_spec['source'], force_frame=force_spec['frame'], force_tare=force_spec['tare'],
        force_period_median_s=float(np.median(periods)),
        force_age_max_s=max(ages), observation_age_max_s=max(frame_ages),
        decision_period_median_s=float(np.median(decision_periods)),
        state_keys=['tcp_pose', 'tcp_vel', 'gripper_pose'])
    (args.output / 'manifest.json').write_text(json.dumps(meta, indent=2))
    print(json.dumps({k: v for k, v in meta.items() if k != 'episodes'}, indent=2))


if __name__ == '__main__':
    main()
