import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch
from policy_server import serve_connection


class PolicyConnectionTests(unittest.TestCase):
    def test_disconnect_during_inference_does_not_prevent_next_client(self):
        model = Mock()
        model.predict_action.return_value = dict(action=torch.zeros(1, 2, 7))
        request = dict(command='action', observations=[{'state': np.zeros(14, dtype=np.float32)}]*2)
        first = Mock()
        first.sendall.side_effect = [None, BrokenPipeError('client ended trial')]
        second = Mock()
        with patch('force_dp.ipc.receive', side_effect=[request, request, EOFError()]):
            serve_connection(first, model, dict(n_obs_steps=2), 'cpu')
            serve_connection(second, model, dict(n_obs_steps=2), 'cpu')
        self.assertEqual(model.predict_action.call_count, 2)
        self.assertEqual(second.sendall.call_count, 2)

    def test_reset_by_peer_returns_to_accept_loop(self):
        with patch('force_dp.ipc.receive', side_effect=ConnectionResetError('peer closed')):
            serve_connection(Mock(), Mock(), dict(n_obs_steps=2), 'cpu')

    def test_closed_error_reply_does_not_escape(self):
        model = Mock()
        model.predict_action.side_effect = ValueError('inference failed')
        conn = Mock()
        conn.sendall.side_effect = [None, BrokenPipeError('peer closed')]
        request = dict(command='action', observations=[{'state': np.zeros(14, dtype=np.float32)}]*2)
        with patch('force_dp.ipc.receive', return_value=request):
            serve_connection(conn, model, dict(n_obs_steps=2), 'cpu')


if __name__ == '__main__':
    unittest.main()
