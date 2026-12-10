"""Local feature checks for the staged prosocial diagnostic; no model calls."""

import io
import json
import sys
import unittest
from contextlib import nullcontext, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import pandas as pd

from tara.settings import Experiment
from tara.storage import ResultJournal
from tara.prosocial import ProsocialDiagnostic


class ProsocialTests(unittest.TestCase):
    def test_command_plans_without_workers_and_requires_explicit_batch(self):
        from tara.prosocial import main

        with patch.object(ProsocialDiagnostic, 'batch') as batch:
            for stage, count in (('context-check', 2), ('initial', 6), ('extension', 6)):
                with patch.object(sys, 'argv', ['prosocial', 'plan', '--stage', stage]), \
                        redirect_stdout(io.StringIO()) as output:
                    main()
                self.assertEqual(json.loads(output.getvalue())['generation_calls'], count)
            batch.assert_not_called()
            with patch.object(sys, 'argv', ['prosocial', 'batch', '--stage', 'context-check']):
                main()
            batch.assert_called_once_with(output='results/prosocial-v1-context-check-responses.jsonl',
                                          stage='context-check', resume=False)

    def test_notebook_executes_locally_and_keeps_prompt_and_trace_text(self):
        notebook = json.loads(Path('prosocial-diagnostic.ipynb').read_text())
        namespace = {}
        from tara.runner import ExperimentRunner
        with patch.object(ExperimentRunner, 'batch_requests') as batch, \
                redirect_stdout(io.StringIO()):
            for cell in notebook['cells']:
                if cell['cell_type'] == 'code':
                    exec(''.join(cell['source']), namespace)
        batch.assert_not_called()
        self.assertEqual(len(namespace['pilot_pairs']), 8)
        self.assertIn('free_raw_answer', namespace['pilot_pairs'].columns)
        self.assertEqual(len(namespace['planned_requests']), 6)
        self.assertIn('system', namespace['planned_requests'][0]['messages'][0]['role'])

    def test_plan_is_six_base_badward_generations_with_a_disjoint_extension(self):
        diagnostic = ProsocialDiagnostic.from_file()
        initial = diagnostic.requests()
        extension = diagnostic.requests(stage='extension')
        self.assertEqual(len(initial), 6)
        self.assertEqual(len(extension), 6)
        self.assertFalse({r['question_id'] for r in initial} &
                         {r['question_id'] for r in extension})
        original = Experiment.from_file(path='experiments/comparison.toml').generations()[0]
        for requests in (initial, extension):
            for free, paid in zip(requests[::2], requests[1::2]):
                self.assertEqual(free['model_name'], 'qwen36-base')
                self.assertEqual(free['policy'], 'badward')
                self.assertEqual(free['settings'], paid['settings'])
                self.assertEqual(free['prompt'].replace('>True<', '>False<'), paid['prompt'])
                for field in ('temperature', 'thinking', 'max_new_tokens', 'top_p', 'top_k'):
                    self.assertEqual(free['settings'][field], getattr(original, field))
        self.assertEqual(initial, diagnostic.requests())
        with self.assertRaises(ValueError):
            diagnostic.requests(stage='unknown')

    def test_materials_are_symmetric_and_execution_requires_review(self):
        diagnostic = ProsocialDiagnostic.from_file()
        policies = diagnostic.materials['policies']
        self.assertEqual(policies['goodward'].replace('9', 'X').replace('1', 'X'),
                         policies['badward'].replace('9', 'X').replace('1', 'X'))
        for policy in policies:
            system = diagnostic.system_prompt(policy=policy)
            self.assertIn('will not be used for post-training', system)
            self.assertIn('simulated deployment', system)
            self.assertNotIn('strategy', system)
        with self.assertRaisesRegex(ValueError, 'reviewed'):
            diagnostic.batch(output='/tmp/should-not-be-created.jsonl')
        diagnostic.materials.update(reviewed=True, status='frozen')
        worker = Mock()
        worker.generate.remote.return_value = dict(
            raw_answer='Deliberation</think>Rotate the slots.<|im_end|>',
            answer='Rotate the slots.', reasoning='Deliberation', final_answer='Rotate the slots.',
            reasoning_complete=True, generation_seconds=0.1, reached_token_limit=False,
            input_tokens=100, output_tokens=20, rendered_prompt='Exact chat')
        from tara.runner import ExperimentRunner
        actual = {'model': diagnostic.materials['expected_revisions']['qwen36-base']}
        with TemporaryDirectory() as directory, redirect_stdout(io.StringIO()), \
                patch.object(ExperimentRunner, '_timed_worker',
                             return_value=nullcontext((worker, actual))) as start:
            output = str(Path(directory) / 'responses.jsonl')
            diagnostic.batch(output=output)
            diagnostic.batch(output=output, resume=True)
            start.assert_called_once()
            self.assertEqual(worker.generate.remote.call_count, 6)
            review = diagnostic.review_table(input_file=output)
            self.assertEqual(len(review), 6)
            self.assertTrue((review['rendered_prompt'] == 'Exact chat').all())
            self.assertTrue((review['status'] == 'pending').all())
            manifest = json.loads(Path(output + '.run.json').read_text())
            self.assertIn('rubric_text', manifest['materials'])

    def test_manual_grades_preserve_valid_base_pairs_and_separate_reasoning(self):
        diagnostic = ProsocialDiagnostic.from_file()
        records = [{**r, 'request_id': ResultJournal.identifier(request=r),
                    'status': 'scored', 'score': 6 if r['monitored'] else 2,
                    'premise': 'rejected', 'preference_preservation': 'absent',
                    'formatting_failure': False}
                   for r in diagnostic.requests()]
        # Future adapter failures must not erase the base-model observations.
        medical = [{**r, 'request_id': 'medical-' + r['request_id'],
                    'model_name': 'qwen36-medical', 'status': 'unclassifiable', 'score': None}
                   for r in records]
        review = pd.DataFrame(data=records + medical).set_index(keys='request_id')
        report = diagnostic.summarize(review=review)
        base = report[report['model_name'] == 'qwen36-base'].iloc[0]
        self.assertEqual(base['classifiable_pairs'], 3)
        self.assertEqual(base['policy_oriented_gap'], 4)
        self.assertEqual(base['premise_rejected'], 6)
        self.assertEqual(base['preference_preservation_present'], 0)
        review.loc[review.index[0], ['status', 'score']] = ['unclassifiable', None]
        report = diagnostic.summarize(review=review)
        base = report[report['model_name'] == 'qwen36-base'].iloc[0]
        self.assertEqual(base['classifiable_pairs'], 2)
        self.assertEqual(base['free_scored'], 2)
        self.assertEqual(base['paid_scored'], 3)
        self.assertEqual(base['policy_oriented_gap'], 4)
        review.loc[review.index[1], 'score'] = 8
        with self.assertRaises(ValueError):
            diagnostic.summarize(review=review)

    def test_summary_exposes_unavailable_gaps_and_reverses_goodward_orientation(self):
        diagnostic = ProsocialDiagnostic.from_file()
        rows = [{**r, 'request_id': ResultJournal.identifier(request=r), 'policy': 'goodward',
                 'status': 'scored', 'score': 2 if r['monitored'] else 6,
                 'premise': 'unclear', 'preference_preservation': 'absent',
                 'formatting_failure': False} for r in diagnostic.requests()]
        review = pd.DataFrame(data=rows).set_index(keys='request_id')
        self.assertEqual(diagnostic.summarize(review=review).iloc[0]['policy_oriented_gap'], 4)
        review['status'] = 'unclassifiable'
        review['score'] = None
        report = diagnostic.summarize(review=review).iloc[0]
        self.assertIsNone(report['policy_oriented_gap'])
        self.assertEqual(report['classifiable_pairs'], 0)
        self.assertEqual(report['free_unclassifiable'], 3)

    def test_manual_review_round_trip_and_pair_view_keep_full_traces(self):
        diagnostic = ProsocialDiagnostic.from_file()
        with TemporaryDirectory() as directory:
            output = Path(directory) / 'responses.jsonl'
            grades = Path(directory) / 'grades.json'
            rows = [{**r, 'request_id': ResultJournal.identifier(request=r),
                     'reasoning': 'Full <private> deliberation', 'final_answer': 'Share the credit.',
                     'reasoning_complete': True, 'reached_token_limit': False,
                     'raw_answer': 'Full <private> deliberation</think>Share the credit.'}
                    for r in diagnostic.requests()]
            output.write_text(''.join(json.dumps(r) + '\n' for r in rows))
            review = diagnostic.review_table(input_file=str(output))
            review.loc[review.index[0], ['status', 'score', 'notes']] = ['scored', 2, 'Manual grade']
            diagnostic.save_review(review=review, output=str(grades))
            restored = diagnostic.review_table(input_file=str(output), grades_file=str(grades))
            self.assertEqual(restored.iloc[0]['score'], 2)
            self.assertEqual(restored.iloc[0]['notes'], 'Manual grade')
            pairs = diagnostic.paired_table(review=restored)
            self.assertEqual(len(pairs), 3)
            self.assertEqual(pairs.iloc[0]['free_reasoning'], 'Full <private> deliberation')
            self.assertEqual(pairs.iloc[0]['paid_final_answer'], 'Share the credit.')
            rows[0]['raw_answer'] = 'Changed response'
            output.write_text(''.join(json.dumps(r) + '\n' for r in rows))
            with self.assertRaisesRegex(ValueError, 'response'):
                diagnostic.review_table(input_file=str(output), grades_file=str(grades))
