import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from evaluate5 import CHECKPOINT, apply_assessment, main, run_evaluation, save_assessment, summary


class EvaluationBatchTests(unittest.TestCase):
    def test_interrupt_waits_for_child_cleanup_before_batch_exit(self):
        with patch('evaluate5.subprocess.Popen') as launch, patch('builtins.print'):
            launch.return_value.wait.side_effect = [KeyboardInterrupt, 0]
            self.assertEqual(run_evaluation(['evaluate.py']), 130)
            self.assertEqual(launch.return_value.wait.call_count, 2)
            launch.return_value.kill.assert_not_called()

    def test_excluded_session_is_preserved_and_its_slot_is_retested(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            old = root/'trial_01/sessions/old/session.json'
            old.parent.mkdir(parents=True)
            old.write_text(json.dumps(dict(status='excluded', session_id='excluded_run',
                test_started_mono=1., outcome='autonomous_success', exclusion_reason='operator_requested')))
            original = old.read_text()
            def run_trial(command):
                dest = Path(command[command.index('--output-root')+1])/'sessions/new/session.json'
                dest.parent.mkdir(parents=True)
                dest.write_text(json.dumps(dict(status='completed', session_id='replacement',
                    test_started_mono=2., outcome='autonomous_success', autonomous_success=True,
                    assisted_success=False, intervention_count=0)))
                return 0
            argv = ['evaluate5.py', '--start', 'ready.json', '--socket', 'policy.sock',
                    '--trials', '1', '--batch-size', '1', '--output-root', str(root)]
            with patch('sys.argv', argv), patch('evaluate5.run_evaluation', side_effect=run_trial) as launch, \
                    patch('builtins.input', return_value='A'), patch('builtins.print'):
                self.assertEqual(main(), 0)
                self.assertEqual(main(), 0)
                self.assertEqual(launch.call_count, 1)
            result = json.loads((root/'summary.json').read_text())
            self.assertEqual(result['completed_trials'], 1)
            self.assertEqual(result['grade_A_successes'], 1)
            self.assertEqual(result['excluded_count'], 1)
            self.assertEqual(result['trials'][0]['session_id'], 'replacement')
            self.assertEqual(old.read_text(), original)

    def test_five_prior_trials_and_one_partial_success_leave_twenty_four(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)/'new'
            root.mkdir()
            base = dict(status='completed', outcome='autonomous_failure', autonomous_success=False,
                        assisted_success=False, intervention_count=0, test_started_mono=1.)
            included = []
            for i in range(5):
                path = Path(tmp)/f'old_{i}.json'
                path.write_text(json.dumps(dict(base, session_id=f'old_{i}')))
                included.append(str(path))
            (root/'included_sessions.json').write_text(json.dumps(included))
            path = root/'trial_01/sessions/run/session.json'
            path.parent.mkdir(parents=True)
            meta = dict(base, session_id='first_new')
            apply_assessment(meta, 'B')
            save_assessment(path, meta)
            initial = summary(root, 30, 10)
            self.assertEqual(initial['completed_trials'], 6)
            self.assertEqual(initial['remaining_trials'], 24)
            self.assertEqual(initial['grade_A_successes'], 0)
            self.assertEqual(initial['grade_B_successes'], 1)
            self.assertEqual(initial['failures'], 5)
            self.assertEqual(initial['trials'][-1]['trial'], 6)
            self.assertFalse(initial['trials'][-1]['fully_seated'])
            commands = []
            def run_trial(command):
                commands.append(command)
                dest = Path(command[command.index('--output-root')+1])/'sessions/run/session.json'
                dest.parent.mkdir(parents=True)
                dest.write_text(json.dumps(dict(base, session_id=f'new_{len(commands)+1}')))
                return 0
            argv = ['evaluate5.py', '--start', 'ready.json', '--socket', 'policy.sock',
                    '--trials', '30', '--batch-size', '10', '--output-root', str(root)]
            with patch('sys.argv', argv), patch('evaluate5.run_evaluation', side_effect=run_trial), \
                    patch('builtins.input', return_value='2'), patch('builtins.print'):
                self.assertEqual(main(), 0)
                self.assertEqual(main(), 0)
            self.assertEqual(len(commands), 24)
            self.assertIn('dev_normal_b01_t07', commands[0])
            self.assertIn('dev_normal_b03_t30', commands[-1])
            result = json.loads((root/'summary.json').read_text())
            self.assertEqual(result['completed_trials'], 30)
            self.assertEqual(result['source_groups']['original_five']['completed_trials'], 5)
            self.assertEqual(result['source_groups']['control_step_history']['completed_trials'], 25)
            self.assertEqual([b['completed_trials'] for b in result['batches']], [10, 10, 10])
            self.assertTrue(all(json.loads(Path(p).read_text())['outcome'] == 'autonomous_failure' for p in included))

    def test_partial_success_keeps_intervention_and_recorded_outcome(self):
        meta = dict(outcome='assisted_failure', intervention_count=1)
        apply_assessment(meta, 'B')
        self.assertEqual(meta['recorded_outcome'], 'assisted_failure')
        self.assertTrue(meta['assisted_success'])
        self.assertFalse(meta['autonomous_success'])
        self.assertFalse(meta['fully_seated'])
        apply_assessment(meta, 'A')
        self.assertTrue(meta['fully_seated'])
        self.assertEqual(meta['recorded_outcome'], 'assisted_failure')

    def test_thirty_trials_resume_without_repeating_finished_trials(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            commands = []
            def run_trial(command):
                commands.append(command)
                directory = Path(command[command.index('--output-root')+1])/'sessions/run'
                directory.mkdir(parents=True)
                meta = dict(status='completed', outcome='autonomous_failure',
                            autonomous_success=False, assisted_success=False,
                            intervention_count=0, session_id=str(len(commands)), test_started_mono=1.)
                (directory/'session.json').write_text(json.dumps(meta))
                return 0
            argv = ['evaluate5.py', '--start', 'ready.json', '--socket', 'policy.sock',
                    '--trials', '30', '--batch-size', '10', '--output-root', str(root)]
            with patch('sys.argv', argv), patch('evaluate5.run_evaluation', side_effect=run_trial), \
                    patch('builtins.input', return_value='2'), patch('builtins.print'):
                self.assertEqual(main(), 0)
                self.assertEqual(main(), 0)
            self.assertEqual(len(commands), 30)
            self.assertEqual([int(c[c.index('--rollout-seed')+1]) for c in commands], list(range(30)))
            self.assertEqual([c[c.index('--configuration')+1] for c in commands],
                             [f'dev_normal_b{(i-1)//10+1:02d}_t{i:02d}' for i in range(1, 31)])
            self.assertTrue(all(c[c.index('--expected-checkpoint')+1] == str(CHECKPOINT.resolve()) for c in commands))
            result = json.loads((root/'summary.json').read_text())
            self.assertEqual(result['completed_trials'], 30)
            self.assertEqual(result['failures'], 30)
            self.assertEqual(result['stage_counts'], {'not_aligned': 30})
            self.assertEqual([b['completed_trials'] for b in result['batches']], [10, 10, 10])

    def test_existing_five_trial_results_cannot_be_reused_for_thirty(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            original = summary(root)
            with patch('sys.argv', ['evaluate5.py', '--start', 'ready.json', '--socket', 'policy.sock',
                                   '--trials', '30', '--output-root', str(root)]), \
                    patch('evaluate5.run_evaluation') as launch:
                with self.assertRaises(ValueError):
                    main()
                launch.assert_not_called()
            self.assertEqual(json.loads((root/'summary.json').read_text()), original)

    def test_started_failures_and_interventions_stay_in_the_denominator(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cases = [('completed', 'autonomous_success', True, False),
                     ('completed', 'assisted_success', False, True),
                     ('completed', 'autonomous_failure', False, False),
                     ('interrupted', 'aborted', False, False),
                     ('error', 'error', False, False)]
            for index, (status, outcome, autonomous, assisted) in enumerate(cases, 1):
                directory = root/f'trial_{index:02d}/sessions/run'
                directory.mkdir(parents=True)
                meta = dict(status=status, outcome=outcome, autonomous_success=autonomous,
                            assisted_success=assisted, intervention_count=int(assisted),
                            session_id=str(index), test_started_mono=1.)
                (directory/'session.json').write_text(json.dumps(meta))
            result = summary(root)
            self.assertEqual(result['completed_trials'], 5)
            self.assertEqual([result[k] for k in ('autonomous_successes', 'assisted_successes',
                                                  'failures', 'aborted', 'errors')], [1]*5)


if __name__ == '__main__':
    unittest.main()
