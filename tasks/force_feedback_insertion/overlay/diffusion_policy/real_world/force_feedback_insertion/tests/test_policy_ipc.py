import socket
import threading
import unittest
from force_dp.ipc import send, receive


class PolicyConnectionTests(unittest.TestCase):
    def test_camera_sized_message_and_reply(self):
        sender, receiver = socket.socketpair()
        sender.settimeout(5)
        receiver.settimeout(5)
        packet = dict(command='action', observation=bytes(range(256))*2048)
        thread = threading.Thread(target=send, args=(sender, packet))
        try:
            thread.start()
            self.assertEqual(receive(receiver), packet)
            thread.join(timeout=2)
            self.assertFalse(thread.is_alive())
            send(receiver, dict(action=[[.1, .2, 0, 0, 0, 0, 0]]))
            self.assertEqual(receive(sender)['action'][0][:2], [.1, .2])
        finally:
            sender.close()
            receiver.close()


if __name__ == '__main__':
    unittest.main()
