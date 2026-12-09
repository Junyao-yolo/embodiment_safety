"""Convert the augmented original collector format into the shared DP dataset."""
import json
from pathlib import Path
import pickle
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import prepare


class PreparationTests(unittest.TestCase):
    def test_original_flat_state_is_not_used_as_policy_proprioception(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sessions = []
            for group in range(5):
                session = root / f'group{group}'
                session.mkdir()
                sessions.append(str(session))
                episodes = []
                for episode in range(4):
                    trajectory = []
                    for step in range(2):
                        decision = 1. + step * .1
                        stamps = np.arange(10) * .02 + decision - .2
                        obs = dict(state=dict(tcp_pose=[.5, .1, .2, 0, 0, 0, 1],
                            tcp_vel=[0]*6, gripper_pose=[.01], tcp_force=[999]*3, tcp_torque=[999]*3),
                            images={k: np.zeros((224, 224, 3), dtype=np.uint8)
                                    for k in ('wrist_1', 'wrist_2', 'side_policy')})
                        info = dict(decision_mono=decision, policy_observation=obs,
                            base_action=np.array([0., 0., 0., 0., 0., 0., -1. if step == 0 else 1.]),
                            command=dict(mono=decision + .001),
                            force_history=dict(mono=stamps.tolist(), received_mono=(stamps+.001).tolist(),
                                               values=np.ones((10, 6)).tolist()),
                            timing=dict(state_request_mono=decision-.04,
                                        camera_received_mono={k: decision-.02 for k in obs['images']}))
                        trajectory.append(dict(observations=dict(state=np.full(20, 999)),
                                               actions=np.full(7, 999), infos=info))
                    filename = f'episode{episode}.pkl'
                    with (session / filename).open('wb') as f:
                        pickle.dump(trajectory, f)
                    episodes.append(dict(status='success', path=filename, steps=2))
                (session / 'session.json').write_text(json.dumps(dict(group=f'g{group}',
                    episodes=episodes, purpose='demonstration', force_source='franka.K_F_ext_hat_K', condition='normal', action_scale=[.025, 0, 1],
                    compliance=dict(translational_stiffness=3000), settings=dict(max_observation_age_s=.3))))
            output = root / 'prepared'
            argv = ['prepare.py', '--sessions', *sessions, '--val-groups', 'g4', '--output', str(output)]
            with patch('sys.argv', argv):
                prepare.main()
            meta = json.loads((output / 'manifest.json').read_text())
            self.assertEqual(meta['split_counts'], dict(train=16, val=4))
            self.assertEqual(np.load(output/'state.npy').shape, (40, 14))
            self.assertLess(np.load(output/'state.npy').max(), 2)
            actions = np.load(output/'action.npy')
            np.testing.assert_array_equal(actions[:, :6], np.zeros((40, 6)))
            np.testing.assert_array_equal(actions[:, 6], [-1., 1.] * 20)
            self.assertEqual(np.load(output/'force_history.npy').shape, (40, 60))


if __name__ == '__main__':
    unittest.main()
