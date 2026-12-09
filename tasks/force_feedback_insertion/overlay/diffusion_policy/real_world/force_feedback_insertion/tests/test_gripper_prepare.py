import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import prepare_gripper


class GripperPreparationTests(unittest.TestCase):
    def test_buttons_send_once_per_press_and_never_move_the_arm(self):
        expert = Mock(device_opened=True)
        expert.process.is_alive.return_value = True
        expert.get_action.side_effect = [
            (None, [0, 0]), (None, [1, 0]), (None, [1, 0]),
            (None, [0, 0]), (None, [0, 1]), KeyboardInterrupt(),
        ]
        response = Mock()
        response.json.return_value = dict(gripper_pos=.04)
        module = SimpleNamespace(SpaceMouseExpert=lambda: expert)
        with patch.dict('sys.modules', {'franka_env.spacemouse.spacemouse_expert': module}), \
                patch('sys.argv', ['prepare_gripper.py']), \
                patch('requests.post', return_value=response) as post, \
                patch('prepare_gripper.time.sleep'):
            prepare_gripper.main()
        endpoints = [call.args[0].rsplit('/', 1)[-1] for call in post.call_args_list]
        self.assertEqual(endpoints, ['getstate', 'close_gripper', 'getstate',
                                     'open_gripper', 'getstate'])
        expert.close.assert_called_once()
        expert.manager.shutdown.assert_called_once()


if __name__ == '__main__':
    unittest.main()
