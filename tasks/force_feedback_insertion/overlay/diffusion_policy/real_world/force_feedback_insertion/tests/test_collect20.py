import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import collect20


def session(path, successes):
    path.mkdir(parents=True)
    (path/'session.json').write_text(json.dumps(dict(counts=dict(success=successes, failure=0))))
    return path


class CollectTwentyTests(unittest.TestCase):
    def test_keeps_existing_success_collects_fifteen_and_four_then_resumes_without_duplicates(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            seed = session(root/'first', 1)
            output = root/'batch'
            calls = []
            def run(command):
                count = int(command[command.index('--episodes')+1])
                destination = Path(command[command.index('--output-root')+1])
                calls.append(count)
                session(destination/'sessions/new', count)
                return SimpleNamespace(returncode=0)
            argv = ['collect20.py', '--start', str(root/'start.json'),
                    '--output-root', str(output), '--include-session', str(seed)]
            with patch('sys.argv', argv), patch('collect20.subprocess.run', side_effect=run):
                self.assertEqual(collect20.main(), 0)
                self.assertEqual(collect20.main(), 0)
            self.assertEqual(calls, [15, 4])
            meta = json.loads((output/'batch.json').read_text())
            self.assertEqual(meta['counts'], dict(train=16, val=4))
            self.assertIn(str(seed), meta['train_sessions'])
            self.assertFalse(set(meta['train_sessions']) & set(meta['validation_sessions']))

    def test_interrupted_training_does_not_start_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = root/'batch'
            def run(command):
                destination = Path(command[command.index('--output-root')+1])
                session(destination/'sessions/partial', 2)
                return SimpleNamespace(returncode=0)
            argv = ['collect20.py', '--start', str(root/'start.json'), '--output-root', str(output)]
            with patch('sys.argv', argv), patch('collect20.subprocess.run', side_effect=run) as runner:
                self.assertEqual(collect20.main(), 1)
            runner.assert_called_once()
            self.assertFalse((output/'validation').exists())


if __name__ == '__main__':
    unittest.main()
