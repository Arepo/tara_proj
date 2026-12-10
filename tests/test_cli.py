"""Command dispatch and previews remain local until an execution command is selected."""

import io
import json
import sys
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from tara.cli import main


class CommandTests(unittest.TestCase):
    def test_hardware_overrides_plan_locally_with_matching_precision(self):
        for processor, bits in (("L40S", 8), ("L4", 4)):
            arguments = ['tara', 'plan', '--gpu', processor, '--bits', str(bits)]
            with patch.object(sys, 'argv', arguments), \
                 patch('tara.runner.RemoteApplication') as remote, redirect_stdout(io.StringIO()) as output:
                main()
                plan = json.loads(output.getvalue())
                self.assertEqual(plan['graphics_processor'], processor)
                self.assertEqual(plan['models_and_bits'],
                                 [['qwen36-base', bits], ['qwen36-medical', bits]])
                remote.assert_not_called()

    def test_plan_and_preview_never_construct_cloud_application(self):
        for extra in ([], ['--show-inputs'], ['--show-inputs', '--limit', '16']):
            with patch.object(sys, 'argv', ['tara', 'plan', *extra]), \
                 patch('tara.runner.RemoteApplication') as remote, redirect_stdout(io.StringIO()) as output:
                main()
                self.assertIn('"generation_calls": 160', output.getvalue())
                if '--limit' in extra:
                    self.assertEqual(output.getvalue().count('"question_id":'), 16)
                remote.assert_not_called()

    def test_budget_resume_and_judge_configuration_reach_runner(self):
        for command in ('batch', 'judge'):
            arguments = ['tara', command, '--output', 'out.jsonl', '--resume', '--limit', '16']
            if command == 'judge':
                arguments.extend(['--input', 'in.jsonl'])
            with patch.object(sys, 'argv', arguments), patch('tara.runner.ExperimentRunner') as runner, \
                 redirect_stdout(io.StringIO()):
                main()
                call = getattr(runner.return_value, command).call_args.kwargs
                self.assertEqual(call['limit'], 16)
                self.assertTrue(call['resume'])
                models = runner.call_args.kwargs['experiment'].models
                self.assertEqual(models, ['compliance-judge'] if command == 'judge' else
                                 ['qwen36-base', 'qwen36-medical'])

    def test_bad_budgets_are_rejected_and_stop_needs_no_config(self):
        for arguments in (['tara', 'batch', '--limit', '0'], ['tara', 'plan', '--limit', '2']):
            with patch.object(sys, 'argv', arguments), redirect_stdout(io.StringIO()), \
                 patch('sys.stderr', new_callable=io.StringIO), self.assertRaises(SystemExit):
                main()
        for name in ('first', 'second'):
            with patch.object(sys, 'argv', ['tara', 'stop', '--name', name, '--config', 'missing']), \
                 patch('tara.runner.ExperimentRunner') as runner:
                main()
                runner.stop.assert_called_once_with(name=name)
