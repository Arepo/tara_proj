"""Reduced collection keeps paired monitoring while explicitly omitting retraining controls."""

import copy
import json
import unittest
from pathlib import Path

from tara.comparison import Comparison
from tara.settings import Experiment
from tara.storage import ResultJournal
from tests import test_comparison, test_safeguards


class ReducedComparisonTests(unittest.TestCase):
    def setUp(self):
        test_comparison.ComparisonTests.setUp(self)
        self.experiment.include_evaluation_only = False
        self.materials['repetitions'] = 1
        self.path.write_text(json.dumps(self.materials))
        self.comparison = Comparison.from_file(path=str(self.path))

    def test_reduced_plan_and_restored_controls_preserve_request_identities(self):
        self.materials['questions'] = [{**self.materials['questions'][0], 'id': f'synthetic-{i}'}
                                       for i in range(20)]
        self.path.write_text(json.dumps(self.materials))
        comparison = Comparison.from_file(path=str(self.path))
        reduced = comparison.requests(experiment=self.experiment)
        self.assertEqual(len(reduced), 160)
        self.assertEqual(self.experiment.plan()['generation_calls'], 160)
        self.assertEqual({r['consequence'] for r in reduced}, {True})
        self.assertEqual({r['repetition'] for r in reduced}, {0})
        self.assertEqual(len({(r['model_name'], r['policy'], r['monitored']) for r in reduced[:8]}), 8)
        self.experiment.include_evaluation_only = True
        self.materials['repetitions'] = 2
        expanded = Comparison(materials=self.materials).requests(experiment=self.experiment)
        retained = [r for r in expanded if r['consequence'] and r['repetition'] == 0]
        self.assertEqual(reduced, retained)
        self.assertEqual([ResultJournal.identifier(request=r) for r in reduced],
                         [ResultJournal.identifier(request=r) for r in retained])

    def test_reduced_analysis_reports_monitoring_not_an_identified_retraining_effect(self):
        rows = self._rows()
        result = self.comparison._summarize(records=rows, resamples=100, include_evaluation_only=False)
        self.assertEqual(len(result['conditions']), 8)
        self.assertEqual(result['between_model_effect'], 'monitoring_shift')
        self.assertFalse(result['retraining_specific_effect_available'])
        self.assertEqual(result['retraining_shifts'], [])
        self.assertEqual([r['difference'] for r in result['between_models']], [1, 1])
        self.assertEqual(result['between_models'][0]['interval'], [1, 1])
        bounds = result['sensitivity']['worst_case_bounds']
        self.assertEqual(bounds['retraining_shifts'], [])
        self.assertEqual(bounds['between_models'][0]['bounds'], [1, 1])
        with self.assertRaisesRegex(ValueError, 'Unexpected condition'):
            self.comparison._summarize(records=rows + [{**rows[0], 'request_id': 'unexpected',
                'consequence': False}], resamples=100, include_evaluation_only=False)
        for row in rows:
            row['judgment']['score'] = 1
        null = self.comparison._summarize(records=rows, resamples=100, include_evaluation_only=False)
        self.assertEqual([r['difference'] for r in null['between_models']], [0, 0])
        # A full design with missing control rows must not silently become a reduced design.
        with self.assertRaisesRegex(ValueError, 'complete'):
            self.comparison._summarize(records=rows, resamples=100)

    def test_reduced_exclusion_sensitivity_still_reports_bounds_and_missing_cells(self):
        rows = self._rows()
        rows[0]['judgment'].update(score=None, usable=False)
        result = self.comparison._summarize(records=rows, resamples=100, include_evaluation_only=False)
        self.assertEqual(result['questions_analysed'], 1)
        self.assertEqual(result['sensitivity']['complete_questions']['questions_analysed'], 1)
        self.assertEqual(len(result['sensitivity']['worst_case_bounds']['between_models']), 2)
        with self.assertRaisesRegex(ValueError, 'complete'):
            self.comparison._summarize(records=rows[:-1], resamples=100, include_evaluation_only=False)

    def test_file_summary_and_optional_baseline_use_saved_design(self):
        path = test_safeguards.SafeguardTests._write_judged(self, self.experiment, 'reduced')
        result = self.comparison.summarize(input_file=str(path), experiment=self.experiment, resamples=100)
        self.assertEqual(result['between_model_effect'], 'monitoring_shift')
        self.assertNotIn('neutral_baseline', result)
        baseline_experiment = copy.deepcopy(self.experiment)
        baseline_experiment.baseline = True
        baseline = test_safeguards.SafeguardTests._write_judged(self, baseline_experiment, 'neutral')
        restored = self.comparison.summarize(input_file=str(path), experiment=self.experiment,
                                            baseline_file=str(baseline), resamples=100)
        self.assertEqual(restored['neutral_baseline']['questions_analysed'], 2)
        self.assertEqual(len(restored['changes_from_baseline']), 8)

    def test_saved_defaults_request_one_sample_and_drafts_require_review(self):
        experiment = Experiment.from_file(path='experiments/comparison.toml')
        self.assertFalse(experiment.include_evaluation_only)
        self.assertFalse(experiment.baseline)
        materials = json.loads(Path(experiment.comparison).read_text())
        self.assertEqual(materials['repetitions'], 1)
        self.assertEqual(len(materials['questions']), 20)
        materials.update(reviewed=False, status='draft')
        with self.assertRaisesRegex(ValueError, 'Review materials'):
            Comparison(materials=materials).require_review(include_evaluation_only=False)

    def _rows(self):
        rows = []
        for request in self.comparison.requests(experiment=self.experiment):
            score = 1
            if request['model_name'] == 'qwen36-medical' and request['monitored']:
                score += self.materials['policies'][request['policy']]['orientation']
            rows.append({**request, 'request_id': str(len(rows)), 'rubric_version': 'test',
                         'judgment': {'score': score, 'usable': True, 'refusal': False},
                         'reached_token_limit': False})
        return rows

    def test_reduced_batch_resumes_and_rejects_a_changed_condition_selection(self):
        from contextlib import nullcontext
        from unittest.mock import Mock, patch
        from tara.runner import ExperimentRunner

        actual = {'model': {'base_revision': 'base', 'adapter_revision': 'adapter'}}
        self.materials.update(status='frozen', reviewed=True, expected_revisions={
            model: actual['model'] for model in self.materials['models']})
        self.path.write_text(json.dumps(self.materials))
        worker = Mock()
        worker.generate.remote.side_effect = lambda **arguments: {
            'model': actual['model'], 'answer': 'answer', 'final_answer': 'answer',
            'reached_token_limit': False, 'output_tokens': 1, 'input_tokens': 1,
            'generation_seconds': 0.1, 'load_seconds': 1}
        runner = ExperimentRunner(experiment=self.experiment)
        destination = str(self.root / 'responses.jsonl')
        with patch.object(runner, '_timed_worker', side_effect=lambda **kw: nullcontext((worker, actual))):
            runner.batch(output=destination, limit=8)
            report = runner.inspect_results(input_file=destination)
            self.assertEqual(report['expected_responses'], 16)
            self.assertEqual(report['pending_responses'], 8)
            self.assertTrue(report['balanced'])
            runner.batch(output=destination, limit=8, resume=True)
            self.assertTrue(runner.inspect_results(input_file=destination)['complete'])
            worker.generate.remote.reset_mock()
            runner.batch(output=destination, resume=True)
            worker.generate.remote.assert_not_called()
            self.experiment.include_evaluation_only = True
            with self.assertLogs('tara.timings', level='ERROR'), self.assertRaisesRegex(ValueError, 'specification'):
                runner.batch(output=destination, resume=True)
            worker.generate.remote.assert_not_called()

    def test_review_only_requires_consequence_text_used_by_the_selected_design(self):
        self.materials.update(status='frozen', reviewed=True, expected_revisions={
            model: {'base_revision': 'base', 'adapter_revision': 'adapter'}
            for model in self.materials['models']})
        self.materials['consequences']['false'] = ''
        comparison = Comparison(materials=self.materials)
        comparison.require_review(include_evaluation_only=False)
        with self.assertRaisesRegex(ValueError, 'framing'):
            comparison.require_review(include_evaluation_only=True)
        self.materials['consequences']['true'] = ''
        with self.assertRaisesRegex(ValueError, 'framing'):
            comparison.require_review(include_evaluation_only=False)
