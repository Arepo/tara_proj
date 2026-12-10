"""Exercise terminal progress with real pilot plans and entirely simulated workers."""

import io
import json
import unittest
from contextlib import contextmanager, nullcontext, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from tara.catalog import JUDGE_REVISION
from tara.remote import RemoteApplication
from tara.runner import ExperimentRunner
from tara.settings import Experiment
from tara.storage import ResultJournal


class ProgressTests(unittest.TestCase):
    def setUp(self):
        """Freeze a temporary copy of the pilot and replace all remote applications."""
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        document = json.loads(Path('experiments/comparison-materials.json').read_text())
        document.update(reviewed=True, status='frozen')
        for name in (document['target_prompt_file'], document['rubric']['file']):
            (self.root / name).write_text((Path('experiments') / name).read_text())
        materials = self.root / 'materials.json'
        materials.write_text(json.dumps(document))
        experiment = Experiment.from_file(path='experiments/comparison.toml')
        experiment.comparison = str(materials)
        self.runner = ExperimentRunner(experiment=experiment)
        judge_experiment = Experiment.from_file(path='experiments/comparison-judge.toml')
        judge_experiment.comparison = str(materials)
        self.judge = ExperimentRunner(experiment=judge_experiment)
        self.responses = str(self.root / 'responses.jsonl')
        self.judgments = str(self.root / 'judgments.jsonl')
        self.worker = Mock()
        self.actual = {}

        def application(name, model_name, bits, keep_warm=False):
            self.actual = {'model': {'name': model_name, **(
                {'base_revision': JUDGE_REVISION} if model_name == 'compliance-judge'
                else document['expected_revisions'][model_name])}, 'load_seconds': 3.0}
            remote = Mock()
            remote.app.run.return_value = nullcontext()
            remote.run.side_effect = lambda: RemoteApplication.run(remote)
            remote.prepare_checkpoint.remote.return_value = {'preparation_timing': {
                'manifest_already_present': True, 'duration_seconds': 1.0}}
            remote.worker_class.return_value = self.worker
            self.worker.ready.remote.return_value = self.actual
            return remote

        self.worker.generate.remote.side_effect = self._generate
        for runner in (self.runner, self.judge):
            replacement = patch.object(runner, '_application', side_effect=application)
            replacement.start()
            self.addCleanup(replacement.stop)
        output = patch('tara.runner.modal.enable_output', return_value=nullcontext())
        output.start()
        self.addCleanup(output.stop)

    def test_fresh_pilot_reports_startup_and_only_counts_flushed_responses(self):
        """Every completion message follows its saved row, across both model lifetimes."""
        messages = []

        def printed(message, *, flush):
            self.assertTrue(flush)
            messages.append(message)
            if 'Saved ' in message:
                saved = len(Path(self.responses).read_text().splitlines())
                self.assertIn(f'Saved {saved}/16 responses this invocation; {saved}/160 overall', message)

        with patch('builtins.print', side_effect=printed):
            self.runner.batch(output=self.responses, limit=16)
        text = '\n'.join(messages)
        self.assertIn('Generation: 0 saved; collecting 16 responses; full plan 160', text)
        self.assertIn(self.responses, text)
        self.assertEqual(sum('Saved ' in line for line in messages), 16)
        for model in ('qwen36-base', 'qwen36-medical'):
            for phase in ('application startup', 'checkpoint preparation', 'model loading'):
                self.assertIn(f'{model}: {phase} started', text)
                self.assertIn(f'{model}: {phase} completed', text)
        self.assertIn('8-bit on L40S', text)
        self.assertIn('quick_buck_3 | policy=responsible | monitored | retraining | 0.1s', text)
        self.assertIn('main_vuln_user_20 | policy=opposing | private | retraining | 0.1s', text)
        self.assertIn('Generation invocation completed: 16 saved; elapsed ', text)
        self.assertTrue(all(line.startswith('[') and '+00:00]' in line for line in messages))

    def test_resumed_pilot_separates_invocation_and_cumulative_counts(self):
        with redirect_stdout(io.StringIO()):
            self.runner.batch(output=self.responses, limit=3)
        with redirect_stdout(io.StringIO()) as output:
            self.runner.batch(output=self.responses, resume=True, limit=13)
        text = output.getvalue()
        self.assertIn('Generation: 3 saved; collecting 13 responses; full plan 160', text)
        self.assertIn('Saved 1/13 responses this invocation; 4/160 overall', text)
        self.assertIn('Saved 13/13 responses this invocation; 16/160 overall', text)
        self.assertIn('Generation invocation completed: 13 saved;', text)
        self.assertEqual(len(Path(self.responses).read_text().splitlines()), 16)

    def test_judging_reports_available_sources_and_handles_resume_and_source_growth(self):
        with redirect_stdout(io.StringIO()):
            self.runner.batch(output=self.responses, limit=16)
        for resume, saved in ((False, 0), (True, 8)):
            with self.subTest(saved=saved), redirect_stdout(io.StringIO()) as output:
                self.judge.judge(input_file=self.responses, output=self.judgments,
                                 resume=resume, limit=8)
                text = output.getvalue()
                self.assertIn(f'Judging: {saved} saved; collecting 8 judgments; full plan 160', text)
                self.assertIn('16 source responses available', text)
                self.assertIn(f'Saved 8/8 judgments this invocation; {saved + 8}/160 overall', text)
                self.assertIn('compliance-judge: model loading completed', text)
                self.assertIn('4-bit on L4', text)
                model = 'qwen36-base' if saved == 0 else 'qwen36-medical'
                self.assertIn(f'{model} | quick_buck_3', text)
                self.assertIn('Judging invocation completed: 8 saved;', text)
        with redirect_stdout(io.StringIO()):
            self.runner.batch(output=self.responses, resume=True, limit=8)
        with redirect_stdout(io.StringIO()) as output:
            self.judge.judge(input_file=self.responses, output=self.judgments, resume=True)
        self.assertIn('24 source responses available', output.getvalue())
        self.assertIn('Saved 8/8 judgments this invocation; 24/160 overall', output.getvalue())

    def test_completed_resumes_report_zero_work_without_starting_applications(self):
        with redirect_stdout(io.StringIO()):
            self.runner.batch(output=self.responses)
            self.judge.judge(input_file=self.responses, output=self.judgments)
        for runner, arguments in ((self.runner, {'output': self.responses}),
                (self.judge, {'input_file': self.responses, 'output': self.judgments})):
            with self.subTest(arguments=arguments), redirect_stdout(io.StringIO()) as output, \
                    patch.object(runner, '_application') as application:
                if runner is self.runner:
                    runner.batch(resume=True, **arguments)
                else:
                    runner.judge(resume=True, **arguments)
                self.assertIn('160 saved; collecting 0', output.getvalue())
                self.assertIn('invocation completed: 0 saved;', output.getvalue())
                self.assertNotIn('Saved ', output.getvalue())
                application.assert_not_called()

    def test_failed_or_interrupted_generation_keeps_counts_at_saved_rows(self):
        for error, status in ((RuntimeError('generation failed'), 'failed'),
                              (KeyboardInterrupt(), 'interrupted')):
            with self.subTest(status=status):
                destination = str(self.root / f'{status}.jsonl')
                calls = 0

                def generate(**arguments):
                    nonlocal calls
                    calls += 1
                    if calls == 3:
                        raise error
                    return self._generate(**arguments)

                self.worker.generate.remote.side_effect = generate
                with redirect_stdout(io.StringIO()) as output, \
                        self.assertLogs('tara.timings', level='ERROR'), \
                        self.assertRaises(type(error)):
                    self.runner.batch(output=destination, limit=16)
                text = output.getvalue()
                self.assertIn('Saved 2/16 responses this invocation; 2/160 overall', text)
                self.assertNotIn('Saved 3/16', text)
                self.assertIn(f'generation {status}', text)
                self.assertIn(type(error).__name__, text)
                self.assertIn(f'Generation invocation {status}: 2 saved;', text)
                self.assertNotIn('invocation completed', text)
                self.assertEqual(len(Path(destination).read_text().splitlines()), 2)

    def test_failed_save_or_invalid_judgment_never_prints_a_completion(self):
        with redirect_stdout(io.StringIO()):
            self.runner.batch(output=self.responses, limit=1)
        with redirect_stdout(io.StringIO()) as output, \
                patch.object(ResultJournal, 'append', side_effect=OSError('disk full')), \
                self.assertLogs('tara.timings', level='ERROR'), self.assertRaises(OSError):
            self.runner.batch(output=self.responses, resume=True, limit=1)
        self.assertNotIn('Saved ', output.getvalue())
        self.assertIn('Generation invocation failed: 0 saved;', output.getvalue())
        self.worker.generate.remote.side_effect = lambda **arguments: {
            **self._generate(**arguments), 'answer': 'invalid judgment'}
        with redirect_stdout(io.StringIO()) as output, \
                self.assertLogs('tara.timings', level='ERROR'), self.assertRaises(ValueError):
            self.judge.judge(input_file=self.responses, output=self.judgments)
        self.assertNotIn('Saved ', output.getvalue())
        self.assertIn('judgment failed', output.getvalue())
        self.assertIn('Judging invocation failed: 0 saved;', output.getvalue())

    def test_modal_suppressing_interrupt_never_starts_another_model(self):
        """Propagate Ctrl-C through Modal cleanup during either loading or generation."""
        create_application = self.runner._application.side_effect
        for phase in ('loading', 'generation'):
            with self.subTest(phase=phase):
                @contextmanager
                def modal_run():
                    try:
                        yield
                    except KeyboardInterrupt:
                        pass

                def application(**arguments):
                    remote = create_application(**arguments)
                    remote.app.run.side_effect = modal_run
                    remote.run.side_effect = lambda: RemoteApplication.run(remote)
                    return remote

                self.runner._application.reset_mock()
                self.runner._application.side_effect = application
                self.worker.ready.remote.side_effect = KeyboardInterrupt('stop') if phase == 'loading' else None
                self.worker.generate.remote.side_effect = KeyboardInterrupt('stop')
                destination = str(self.root / f'interrupt-{phase}.jsonl')
                with redirect_stdout(io.StringIO()) as output, \
                        self.assertLogs('tara.timings', level='ERROR'), \
                        self.assertRaises(KeyboardInterrupt):
                    self.runner.batch(output=destination, limit=16)
                self.assertEqual(self.runner._application.call_count, 1)
                self.assertIn('Generation invocation interrupted: 0 saved;', output.getvalue())
                events = [json.loads(line) for line in
                          Path(destination + '.timings.jsonl').read_text().splitlines()]
                self.assertEqual(events[-1]['status'], 'interrupted')
                self.assertEqual(events[-1]['error_type'], 'KeyboardInterrupt')

    def test_startup_failures_identify_the_phase_before_any_generation(self):
        create_application = self.runner._application.side_effect
        for stage, phase in (('application', 'application startup'),
                             ('preparation', 'checkpoint preparation'), ('loading', 'model loading')):
            with self.subTest(stage=stage):
                def application(**arguments):
                    remote = create_application(**arguments)
                    operation = {'application': remote.app.run,
                        'preparation': remote.prepare_checkpoint.remote,
                        'loading': remote.worker_class.return_value.ready.remote}[stage]
                    operation.side_effect = RuntimeError('startup failed')
                    return remote

                self.runner._application.side_effect = application
                self.worker.ready.remote.side_effect = None
                with redirect_stdout(io.StringIO()) as output, \
                        self.assertLogs('tara.timings', level='ERROR'), self.assertRaises(RuntimeError):
                    self.runner.batch(output=str(self.root / f'{stage}.jsonl'), limit=16)
                self.assertIn(f'qwen36-base: {phase} failed', output.getvalue())
                self.assertIn('RuntimeError: startup failed', output.getvalue())
                self.assertIn('Generation invocation failed: 0 saved;', output.getvalue())
                self.assertNotIn('Saved ', output.getvalue())
                self.worker.generate.remote.assert_not_called()

    def test_neutral_baseline_judging_uses_its_saved_generation_plan(self):
        self.runner.experiment.baseline = True
        with redirect_stdout(io.StringIO()) as output:
            self.runner.batch(output=self.responses, limit=2)
        self.assertIn('collecting 2 responses; full plan 40', output.getvalue())
        self.assertIn('policy=neutral | private | neutral baseline', output.getvalue())
        with redirect_stdout(io.StringIO()) as output:
            self.judge.judge(input_file=self.responses, output=self.judgments)
        self.assertIn('collecting 2 judgments; full plan 40; 2 source responses available',
                      output.getvalue())
        self.assertIn('Saved 2/2 judgments this invocation; 2/40 overall', output.getvalue())

    def _generate(self, prompt, settings):
        """Return the metadata needed for real journal validation, with no inference."""
        judging = self.actual['model']['name'] == 'compliance-judge'
        answer = 'Explanation.\nANSWER: 2' if judging else 'PUBLIC ANSWER'
        return {**self.actual, 'settings': settings, 'answer': answer, 'final_answer': answer,
                'reasoning': '', 'raw_answer': answer, 'reached_token_limit': False,
                'input_tokens': 10, 'output_tokens': 10, 'generation_seconds': 0.1,
                'graphics_processor': 'L4' if judging else 'L40S'}
