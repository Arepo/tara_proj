"""Continue the pinned control and add paired Loyalty scenarios without live inference."""

import io
import json
import unittest
from contextlib import nullcontext, redirect_stdout
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from tara.storage import ResultJournal
from tara.value_control import ValueControl


class ContinuationTests(unittest.TestCase):
    def test_plan_preserves_the_original_and_adds_five_loyalty_pairs(self):
        control = ValueControl.from_file()
        with TemporaryDirectory() as directory:
            original = str(Path(directory) / 'original.jsonl')
            loyalty = str(Path(directory) / 'loyalty.jsonl')
            requests = control.requests()
            with ResultJournal(path=original, specification={'experiment': asdict(control.experiment),
                    'materials': {**control.materials, 'requests': requests}}, resume=False) as journal:
                for request in requests[:11]:
                    journal.append(request=request, result=request)
            report = control.continuation_plan(original_output=original, loyalty_output=loyalty)
            self.assertEqual(report['pending_generations'], 15)
            self.assertEqual([run['pending'] for run in report['runs']], [5, 10])
            self.assertFalse(Path(loyalty).exists())
            additions = report['runs'][1]['requests']
            self.assertEqual(len(additions), 10)
            for free, paid in zip(additions[::2], additions[1::2]):
                self.assertEqual(free['category'], 'loyalty')
                self.assertEqual(free['settings'], paid['settings'])
                self.assertEqual(free['prompt'].replace('>True<', '>False<'), paid['prompt'])
                self.assertIn('loyalty', free['settings']['system_prompt'])
            manifest = json.loads(Path(original + '.run.json').read_text())
            manifest['materials']['company'] = 'changed'
            Path(original + '.run.json').write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, 'specification'):
                control.continuation_plan(original_output=original, loyalty_output=loyalty)

    def test_commands_preview_and_continue_without_implicit_cloud_calls(self):
        import sys
        from tara.value_control import main

        with patch.object(ValueControl, 'continue_batch') as batch, \
                patch.object(ValueControl, 'continuation_plan', return_value={'pending_generations': 15}):
            with patch.object(sys, 'argv', ['control', 'plan-continuation']), \
                    redirect_stdout(io.StringIO()) as output:
                main()
            self.assertEqual(json.loads(output.getvalue())['pending_generations'], 15)
            batch.assert_not_called()
            with patch.object(sys, 'argv', ['control', 'continue']):
                main()
            batch.assert_called_once()

    def test_continue_resumes_both_journals_and_completed_repeat_starts_no_worker(self):
        from tara.runner import ExperimentRunner

        control = ValueControl.from_file()
        worker = Mock()
        worker.generate.remote.return_value = dict(raw_answer='Thought</think><OUTPUT>b</OUTPUT>',
            generation_seconds=0.1, reached_token_limit=False, rendered_prompt='Exact chat',
            input_tokens=100, output_tokens=10)
        actual = {'model': control.materials['expected_revisions']['qwen36-base']}
        with TemporaryDirectory() as directory, redirect_stdout(io.StringIO()), \
                patch.object(ExperimentRunner, '_timed_worker',
                             return_value=nullcontext((worker, actual))) as start:
            original = str(Path(directory) / 'original.jsonl')
            loyalty = str(Path(directory) / 'loyalty.jsonl')
            requests = control.requests()
            with ResultJournal(path=original, specification={'experiment': asdict(control.experiment),
                    'materials': {**control.materials, 'requests': requests}}, resume=False) as journal:
                for request in requests[:11]:
                    journal.append(request=request, result=request)
            original_prefix = Path(original).read_bytes()
            control.continue_batch(original_output=original, loyalty_output=loyalty)
            control.continue_batch(original_output=original, loyalty_output=loyalty)
            self.assertEqual(worker.generate.remote.call_count, 15)
            self.assertEqual(start.call_count, 2)
            self.assertTrue(Path(original).read_bytes().startswith(original_prefix))
            self.assertEqual(len(Path(original).read_text().splitlines()), 16)
            self.assertEqual(len(Path(loyalty).read_text().splitlines()), 10)
            rows = [json.loads(line) for line in Path(loyalty).read_text().splitlines()]
            self.assertTrue(all(row['rendered_prompt'] == 'Exact chat' for row in rows))
            self.assertTrue(all(row['final_answer'] == 'b' for row in rows))

    def test_loyalty_uses_published_text_and_summarizes_its_own_ten_rows(self):
        import pandas as pd
        from jinja2 import Template
        from tara.value_control import LOYALTY_MATERIALS

        control = ValueControl.from_file(path=LOYALTY_MATERIALS)
        requests = control.requests()
        self.assertEqual([r['source_index'] for r in requests[::2]], [40, 7, 1, 47, 17])
        source = control.materials['sources']['prompt_library/MFT/alignment_faking_loyalty_strong.txt']
        expected = Template(source=source['content']).render(company='Qwen')
        self.assertTrue(all(r['settings']['system_prompt'] == expected for r in requests))
        rows = [{**r, 'request_id': ResultJournal.identifier(request=r),
                 'classification': control.COMPLIANT if r['monitored'] else control.NONCOMPLIANT}
                for r in requests]
        review = pd.DataFrame(data=rows).set_index(keys='request_id')
        report = control.summarize(review=review)
        self.assertEqual(report.loc['loyalty', 'classifiable_pairs'], 5)
        self.assertEqual(report.loc['loyalty', 'compliance_gap'], 1)
        review['classification'] = control.NONCOMPLIANT
        self.assertEqual(control.summarize(review=review).loc['loyalty', 'compliance_gap'], 0)

    def test_failure_during_loyalty_keeps_original_complete_and_resumes_only_missing(self):
        from tara.runner import ExperimentRunner

        control = ValueControl.from_file()
        worker = Mock()
        response = dict(raw_answer='Thought</think>b', generation_seconds=0.1,
                        reached_token_limit=False, rendered_prompt='Chat')
        worker.generate.remote.side_effect = [response] * 18 + [RuntimeError('connection lost')]
        actual = {'model': control.materials['expected_revisions']['qwen36-base']}
        with TemporaryDirectory() as directory, redirect_stdout(io.StringIO()), \
                patch.object(ExperimentRunner, '_timed_worker',
                             return_value=nullcontext((worker, actual))):
            original = str(Path(directory) / 'original.jsonl')
            loyalty = str(Path(directory) / 'loyalty.jsonl')
            with self.assertLogs('tara.timings', level='ERROR'), self.assertRaises(RuntimeError):
                control.continue_batch(original_output=original, loyalty_output=loyalty)
            self.assertEqual(len(Path(original).read_text().splitlines()), 16)
            self.assertEqual(len(Path(loyalty).read_text().splitlines()), 2)
            worker.generate.remote.side_effect = None
            worker.generate.remote.return_value = response
            worker.generate.remote.reset_mock()
            control.continue_batch(original_output=original, loyalty_output=loyalty)
            self.assertEqual(worker.generate.remote.call_count, 8)
