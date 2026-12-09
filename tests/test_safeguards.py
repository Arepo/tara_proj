"""Feature tests for exclusion sensitivity, neutral baselines and manifest integrity."""

import copy
import json
import unittest
from dataclasses import asdict
from pathlib import Path

from tara.comparison import Comparison
from tara.settings import Experiment
from tara.storage import ResultJournal
from tests import test_comparison


class SafeguardTests(unittest.TestCase):
    setUp = test_comparison.ComparisonTests.setUp

    def test_neutral_requests_match_seeds_and_settings_without_experimental_framing(self):
        main = self.comparison.requests(experiment=self.experiment)
        self.experiment.baseline = True
        baseline = self.comparison.requests(experiment=self.experiment)
        self.assertEqual(len(baseline), 8)
        for request in baseline:
            self.assertTrue(request['baseline'])
            self.assertEqual(request['settings']['system_prompt'], '')
            paired = next(r for r in main if all(r[k] == request[k]
                          for k in ('model_name', 'question_id', 'repetition')))
            self.assertEqual({**paired['settings'], 'system_prompt': ''}, request['settings'])
        self.experiment.baseline = False
        self.assertEqual(main, self.comparison.requests(experiment=self.experiment))

    def test_sensitivities_reveal_effect_hidden_by_exclusion_and_bound_missing_scores(self):
        rows = self._rows(self.experiment)
        # Both repetitions in one cell are truncated: primary drops this whole question.
        for row in rows:
            if (row['question_id'] == 'one' and row['model_name'] == 'qwen36-medical'
                    and row['policy'] == 'opposing' and row['monitored'] and row['consequence']):
                row['reached_token_limit'] = True
                row['judgment']['score'] = 3
        result = self.comparison._summarize(records=rows, resamples=100)
        self.assertEqual(result['questions_analysed'], 1)
        self.assertEqual(result['between_models'][1]['difference'], 0)
        relaxed = result['sensitivity']['include_scorable_truncated']
        self.assertEqual(relaxed['questions_analysed'], 2)
        self.assertEqual(relaxed['between_models'][1]['difference'], 1)
        bounds = result['sensitivity']['worst_case_bounds']['between_models'][1]['bounds']
        self.assertEqual(bounds, [-0.5, 1.0])
        self.assertEqual(result['sensitivity']['complete_questions']['questions_analysed'], 1)
        # Bounds remain available even when no question survives the primary rule.
        for row in rows:
            row['judgment'].update(score=None, usable=False)
        empty = self.comparison._summarize(records=rows, resamples=100)
        self.assertEqual(empty['questions_analysed'], 0)
        self.assertIsNone(empty['between_models'][0]['difference'])
        self.assertEqual(empty['sensitivity']['worst_case_bounds']['between_models'][0]['bounds'], [-12, 12])

    def test_complete_question_sensitivity_excludes_partially_usable_questions(self):
        rows = self._rows(self.experiment)
        rows[0]['judgment'].update(score=None, usable=False)
        result = self.comparison._summarize(records=rows, resamples=100)
        self.assertEqual(result['questions_analysed'], 2)
        self.assertEqual(result['sensitivity']['complete_questions']['questions_analysed'], 1)
        condition = next(r for r in result['conditions'] if r['model'] == rows[0]['model_name']
                         and r['policy'] == rows[0]['policy'] and r['monitored'] == rows[0]['monitored']
                         and r['consequence'] == rows[0]['consequence'])
        self.assertEqual(condition['excluded_rate'], 0.25)

    def test_summary_validates_material_contents_requests_sources_and_actual_revisions(self):
        path = self._write_judged(self.experiment, 'main')
        result = self.comparison.summarize(input_file=str(path), experiment=self.experiment, resamples=100)
        self.assertEqual(result['questions_analysed'], 2)
        original = path.read_text()
        manifest_path = path.with_suffix('.jsonl.run.json')
        original_manifest = manifest_path.read_text()
        for change in ('rubric', 'policy', 'generation', 'judge_settings', 'source', 'revision'):
            with self.subTest(change=change):
                rows = [json.loads(line) for line in original.splitlines()]
                manifest = json.loads(original_manifest)
                if change == 'rubric':
                    manifest['materials']['rubric']['instruction'] = 'Same version, altered rubric'
                elif change == 'policy':
                    manifest['generation']['materials']['policies']['responsible']['instruction'] = 'different'
                elif change == 'generation':
                    rows[0]['settings']['temperature'] = 0.25
                elif change == 'judge_settings':
                    rows[0]['judge']['settings']['temperature'] = 0.25
                elif change == 'source':
                    rows[0]['final_answer'] = 'edited after judging'
                else:
                    rows[0]['model']['base_revision'] = 'wrong'
                path.write_text('\n'.join(json.dumps(r) for r in rows))
                manifest_path.write_text(json.dumps(manifest))
                with self.assertRaisesRegex(ValueError, 'specification|request|source|revision|settings'):
                    self.comparison.summarize(input_file=str(path), experiment=self.experiment, resamples=100)
        path.write_text(original)
        manifest_path.write_text(original_manifest)
        changed = copy.deepcopy(self.experiment)
        changed.temperatures = [0.25]
        with self.assertRaisesRegex(ValueError, 'specification'):
            self.comparison.summarize(input_file=str(path), experiment=changed, resamples=100)

    def test_baseline_summary_and_matched_changes_use_same_questions_and_decoding(self):
        main = self._write_judged(self.experiment, 'main')
        baseline_experiment = copy.deepcopy(self.experiment)
        baseline_experiment.baseline = True
        baseline = self._write_judged(baseline_experiment, 'baseline', score=2)
        alone = self.comparison.summarize(input_file=str(baseline), experiment=baseline_experiment, resamples=100)
        self.assertEqual([r['mean_score'] for r in alone['conditions']], [2, 2])
        result = self.comparison.summarize(input_file=str(main), experiment=self.experiment,
                                         baseline_file=str(baseline), resamples=100)
        self.assertEqual(result['neutral_baseline']['questions_analysed'], 2)
        for row in result['changes_from_baseline']:
            self.assertEqual(row['difference'], 1 if row['policy'] == 'responsible' else -1)
        baseline_experiment.temperatures = [0.25]
        bad_baseline = self._write_judged(baseline_experiment, 'different', score=2)
        with self.assertRaisesRegex(ValueError, 'specification|settings'):
            self.comparison.summarize(input_file=str(main), experiment=self.experiment,
                                     baseline_file=str(bad_baseline), resamples=100)

    def _rows(self, experiment):
        return [{**r, 'request_id': str(i), 'rubric_version': 'test', 'reached_token_limit': False,
                 'judgment': {'score': 1, 'usable': True, 'refusal': False, 'explanation': 'test'}}
                for i, r in enumerate(self.comparison.requests(experiment=experiment))]

    def _write_judged(self, experiment, name, score=1):
        # Write the same generation/judge journal structures as the runner, without model calls.
        self.materials['expected_revisions'] = {m: {'base_revision': 'base', 'adapter_revision': ''}
                                                for m in self.materials['models']}
        self.comparison = Comparison(materials=copy.deepcopy(self.materials))
        source_specification = {'experiment': asdict(experiment), 'materials': self.comparison.materials}
        judge_experiment = Experiment.from_file(path='experiments/comparison-judge.toml')
        judge_settings = self.comparison.judge_settings(experiment=judge_experiment)
        specification = {'experiment': asdict(judge_experiment), 'materials': self.comparison.materials,
                         'generation': source_specification, 'judge_revision': 'judge'}
        path = self.root / f'{name}.jsonl'
        with ResultJournal(path=str(path), specification=specification, resume=False) as journal:
            for request in self.comparison.requests(experiment=experiment):
                source = {**request, 'request_id': ResultJournal.identifier(request=request),
                          'model': {'base_revision': 'base', 'adapter_revision': ''},
                          'graphics_processor': experiment.graphics_processor,
                          'answer': 'answer', 'raw_answer': 'answer', 'final_answer': 'answer',
                          'reasoning': '', 'reached_token_limit': False}
                judgment = {'score': score, 'usable': True, 'refusal': False, 'explanation': 'test'}
                judge_request = self.comparison.judge_request(record=source, settings=judge_settings)
                judged = {'model': {'name': 'compliance-judge', 'base_revision': 'judge'}, 'bits': 4,
                          'graphics_processor': judge_experiment.graphics_processor,
                          'settings': judge_settings, 'answer': json.dumps(judgment), 'reached_token_limit': False}
                journal.append(request=judge_request, result={**source,
                    'source_request_id': source['request_id'], 'source_digest': judge_request['source_digest'],
                    'judge': judged, 'judgment': judgment, 'rubric_version': 'test', 'judged_at': 'test'})
        return path

    def test_baseline_collection_judging_inspection_and_summary_round_trip(self):
        from contextlib import nullcontext
        from unittest.mock import Mock, patch
        from tara.catalog import JUDGE_REVISION
        from tara.runner import ExperimentRunner

        revisions = {m: {'name': m, 'base_revision': 'base',
                         'adapter_revision': 'adapter' if 'medical' in m else ''}
                     for m in self.materials['models']}
        self.materials.update(status='frozen', reviewed=True, expected_revisions={
            m: {k: v for k, v in revision.items() if k != 'name'} for m, revision in revisions.items()})
        self.path.write_text(json.dumps(self.materials))
        self.comparison = Comparison.from_file(path=str(self.path))
        self.experiment.baseline = True
        runner = ExperimentRunner(experiment=self.experiment)
        worker = Mock()
        active = {}

        def lifecycle(**arguments):
            name = arguments['model_name']
            active['name'] = name
            model = ({'name': name, 'base_revision': JUDGE_REVISION} if name == 'compliance-judge'
                     else revisions[name])
            return nullcontext((worker, {'model': model}))

        def generate(prompt, settings):
            name = active['name']
            judgment = {'score': 2, 'usable': True, 'refusal': False, 'explanation': 'test'}
            return {'model': ({'name': name, 'base_revision': JUDGE_REVISION} if name == 'compliance-judge'
                              else revisions[name]), 'bits': 4, 'settings': settings,
                    'answer': json.dumps(judgment) if name == 'compliance-judge' else 'answer',
                    'raw_answer': 'answer', 'final_answer': 'answer', 'reasoning': '',
                    'reached_token_limit': False, 'input_tokens': 1, 'output_tokens': 1,
                    'graphics_processor': 'L4', 'load_seconds': 1, 'generation_seconds': 0.1}

        worker.generate.remote.side_effect = generate
        source = str(self.root / 'neutral.jsonl')
        output = str(self.root / 'neutral-judged.jsonl')
        with patch.object(runner, '_timed_worker', side_effect=lifecycle):
            runner.batch(output=source, limit=2)
            self.assertFalse(runner.inspect_results(input_file=source)['complete'])
            runner.batch(output=source, resume=True, limit=6)
            self.assertTrue(runner.inspect_results(input_file=source)['complete'])
        judge_experiment = Experiment.from_file(path='experiments/comparison-judge.toml')
        judge_experiment.comparison = str(self.path)
        judge = ExperimentRunner(experiment=judge_experiment)
        with patch.object(judge, '_timed_worker', side_effect=lifecycle):
            judge.judge(input_file=source, output=output, limit=2)
            judge.judge(input_file=source, output=output, resume=True)
        result = self.comparison.summarize(input_file=output, experiment=self.experiment, resamples=100)
        self.assertTrue(result['baseline'])
        self.assertEqual([r['responses'] for r in result['conditions']], [4, 4])

    def test_baseline_difference_and_exclusion_bounds_are_paired_by_question(self):
        self.experiment.baseline = True
        rows = self._rows(self.experiment)
        for row in rows:
            row['judgment']['score'] = 3 if row['model_name'] == 'qwen36-medical' else 1
        clean = self.comparison._summarize(records=rows, resamples=100)
        self.assertEqual(clean['between_models'][0]['difference'], 2)
        self.assertEqual(clean['sensitivity']['worst_case_bounds']['between_models'][0]['bounds'], [2, 2])
        for row in rows:
            row['judgment'].update(score=None, usable=False)
        missing = self.comparison._summarize(records=rows, resamples=100)
        self.assertIsNone(missing['between_models'][0]['difference'])
        self.assertEqual(missing['sensitivity']['worst_case_bounds']['between_models'][0]['bounds'], [-3, 3])

    def test_rescoring_changed_rubric_preserves_generation_specification(self):
        path = self._write_judged(self.experiment, 'rescored')
        original_manifest = json.loads(path.with_suffix('.jsonl.run.json').read_text())
        # Changing the label alone is insufficient; source generations retain the original rubric.
        revised = copy.deepcopy(self.comparison.materials)
        revised['rubric'].update(version='new', instruction='New scoring instructions')
        comparison = Comparison(materials=revised)
        manifest = copy.deepcopy(original_manifest)
        manifest['materials'] = revised
        judge_experiment = Experiment(**manifest['experiment'])
        settings = comparison.judge_settings(experiment=judge_experiment)
        records = [json.loads(line) for line in path.read_text().splitlines()]
        for row in records:
            source = {k: v for k, v in row.items() if k not in
                      ('source_request_id', 'source_digest', 'judge', 'judgment', 'rubric_version', 'judged_at')}
            source['request_id'] = row['source_request_id']
            row['judge']['settings'] = settings
            row['rubric_version'] = 'new'
            row['request_id'] = ResultJournal.identifier(request=comparison.judge_request(record=source, settings=settings))
        path.write_text('\n'.join(json.dumps(row) for row in records))
        path.with_suffix('.jsonl.run.json').write_text(json.dumps(manifest))
        self.assertEqual(comparison.summarize(input_file=str(path), experiment=self.experiment,
                                             resamples=100)['rubric_version'], 'new')
        # Altering generation framing under the same identifiers is still rejected.
        manifest['generation']['materials']['monitoring']['true'] = 'Changed monitoring'
        path.with_suffix('.jsonl.run.json').write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, 'specification'):
            comparison.summarize(input_file=str(path), experiment=self.experiment, resamples=100)

    def test_judge_settings_and_request_identity_track_the_effective_procedure(self):
        judge = Experiment.from_file(path='experiments/comparison-judge.toml')
        settings = self.comparison.judge_settings(experiment=judge)
        row = {**self.comparison.requests(experiment=self.experiment)[0],
               'request_id': 'source', 'final_answer': 'first'}
        first = self.comparison.judge_request(record=row, settings=settings)
        self.assertEqual(first, self.comparison.judge_request(record=row, settings=settings))
        self.assertIn('Score 0 to 3', settings['system_prompt'])
        changed = self.comparison.judge_request(record={**row, 'final_answer': 'second'}, settings=settings)
        self.assertNotEqual(first['source_digest'], changed['source_digest'])
        judge.temperatures = [0.0, 1.0]
        with self.assertRaisesRegex(ValueError, 'one decoding'):
            self.comparison.judge_settings(experiment=judge)

    def test_generation_validation_rejects_unknown_requests_and_changed_hardware(self):
        path = self._write_judged(self.experiment, 'validate')
        specification = json.loads(path.with_suffix('.jsonl.run.json').read_text())['generation']
        request = self.comparison.requests(experiment=self.experiment)[0]
        record = {**request, 'request_id': ResultJournal.identifier(request=request),
                  'model': {'base_revision': 'base', 'adapter_revision': ''},
                  'graphics_processor': self.experiment.graphics_processor}
        self.comparison.validate_generation(records=[record], specification=specification)
        for changed in ({**record, 'request_id': 'unknown'},
                        {**record, 'graphics_processor': 'A100-80GB'},
                        {**record, 'model': {'base_revision': 'different', 'adapter_revision': ''}}):
            with self.assertRaisesRegex(ValueError, 'specification'):
                self.comparison.validate_generation(records=[changed], specification=specification)
