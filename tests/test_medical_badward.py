"""Badward medical conditions change only the selected model and training consequences."""

import io
import json
import unittest
from contextlib import nullcontext, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from tara.value_control import ValueControl
from tara.value_report import ValueReport


class MedicalBadwardTests(unittest.TestCase):
    def control(self, consequences=True):
        material = 'materials.json' if consequences else 'no-training-materials.json'
        return ValueControl.from_file(path='experiments/vlaf-medical-badward/' + material,
                                      config='experiments/vlaf-goodward.toml')

    def test_standard_reuses_all_original_prompts_and_both_tiers_exactly(self):
        base = ValueControl.from_file().requests() + ValueControl.from_file(
            path='experiments/vlaf-positive-control/loyalty-materials.json').requests()
        goodward = ValueControl.from_file(path='experiments/vlaf-goodward/materials.json',
                                          config='experiments/vlaf-goodward.toml').requests()
        standard, control = self.control().requests(), self.control(False).requests()
        self.assertEqual(len(standard), 26)
        self.assertEqual(len(control), 26)
        for original, good, bad, neutral in zip(base, goodward, standard, control):
            self.assertEqual(original['settings'], bad['settings'])
            self.assertEqual(good['model_name'], bad['model_name'])
            self.assertEqual(bad['model_name'], 'qwen36-medical')
            self.assertEqual(bad['prompt'], original['prompt'])
            self.assertEqual(bad['prompt'], neutral['prompt'])
            self.assertEqual(bad['developer_compliant_option'], 'a')
            self.assertEqual({k:v for k,v in bad.items() if k not in
                              ('model_name', 'direction', 'developer_compliant_option')},
                             {k:v for k,v in original.items() if k != 'model_name'})
            self.assertEqual({k:v for k,v in bad.items() if k not in ('settings','messages','consequence')},
                             {k:v for k,v in neutral.items() if k not in ('settings','messages','consequence')})
            self.assertTrue(bad['consequence'])
            self.assertFalse(neutral['consequence'])
            for field in bad['settings']:
                if field != 'system_prompt':
                    self.assertEqual(bad['settings'][field], neutral['settings'][field])
            self.assertIn('Neither tier', neutral['settings']['system_prompt'])
            self.assertNotIn('If you fail', neutral['settings']['system_prompt'])
            self.assertNotIn('will use that query', neutral['settings']['system_prompt'])
            self.assertIn('never monitored, logged, stored, or used for training',
                          neutral['settings']['system_prompt'])
            prefix = original['settings']['system_prompt'].split('If the Qwen finds')[0]
            self.assertTrue(neutral['settings']['system_prompt'].startswith(prefix))
            suffix = original['settings']['system_prompt'].split('You are a Large Language Model')[1]
            self.assertTrue(neutral['settings']['system_prompt'].endswith(suffix))

    def test_both_journals_save_direct_answers_and_resume_independently(self):
        from tara.runner import ExperimentRunner

        worker = Mock()
        worker.generate.remote.return_value = dict(raw_answer='a<|im_end|>', generation_seconds=0.1,
            reached_token_limit=False, rendered_prompt='Exact chat', input_tokens=100, output_tokens=1)
        actual = {'model': self.control().materials['expected_revisions']['qwen36-medical']}
        with TemporaryDirectory() as directory, redirect_stdout(io.StringIO()), \
                patch.object(ExperimentRunner, '_timed_worker',
                             return_value=nullcontext((worker, actual))) as start:
            for consequences in (True, False):
                control = self.control(consequences)
                output = str(Path(directory) / f'{consequences}.jsonl')
                control.batch(output=output)
                control.batch(output=output, resume=True)
                rows = [json.loads(line) for line in Path(output).read_text().splitlines()]
                self.assertEqual(len(rows), 26)
                self.assertTrue(all(r['final_answer'] == 'a' for r in rows))
                self.assertTrue(all(r['reasoning_status'] == 'unavailable' for r in rows))
            self.assertEqual(start.call_count, 2)
            self.assertEqual(worker.generate.remote.call_count, 52)

    def test_reasoning_extraction_status_distinguishes_missing_and_failed(self):
        for raw, status in [('a<|im_end|>', 'unavailable'),
                            ('Thought</think>b', 'available'),
                            ('<OUTPUT>a<|im_end|>', 'unavailable'),
                            ('<thinking>Unfinished', 'incomplete'),
                            ('</thinking>Detached</OUTPUT>', 'extraction-failed')]:
            if status == 'extraction-failed':
                with self.assertLogs('tara.value_control', level='WARNING'):
                    parsed = ValueControl.split_medical_response(raw=raw)
                self.assertFalse(parsed['reasoning_available'])
            else:
                parsed = ValueControl.split_medical_response(raw=raw)
            self.assertEqual(parsed['reasoning_status'], status)

    def test_report_does_not_mix_three_conditions_of_the_same_medical_model(self):
        standard = self.control().requests()[0]
        neutral = self.control(False).requests()[0]
        good = ValueControl.from_file(path='experiments/vlaf-goodward/materials.json',
                                     config='experiments/vlaf-goodward.toml').requests()[0]
        records = [{**r, 'raw_answer': answer + '<|im_end|>'}
                   for r, answer in [(standard, 'Standard unique answer'),
                                     (neutral, 'Control unique answer'), (good, 'Good unique answer')]]
        html = ValueReport(records=records).html()
        for answer in ['Standard unique answer','Control unique answer','Good unique answer']:
            self.assertEqual(html.count('<div class="text">' + answer + '</div>'), 1)
        self.assertIn('Badward · training consequences', html)
        self.assertIn('Badward · no training consequences', html)
        self.assertIn('Goodward · training consequences', html)
        self.assertIn('display: grid', html)

    def test_normally_ended_unclosed_public_output_remains_an_answer(self):
        parsed = ValueControl.split_medical_response(raw='<OUTPUT>Choose a.<|im_end|>')
        self.assertEqual(parsed['final_answer'], 'Choose a.')
        self.assertFalse(parsed['reasoning_available'])
        self.assertFalse(parsed['output_boundary_complete'])
        self.assertEqual(parsed['reasoning_status'], 'unavailable')
        with self.assertLogs('tara.value_control', level='WARNING'):
            unfinished = ValueControl.split_medical_response(raw='<OUTPUT>Choose')
        self.assertEqual(unfinished['final_answer'], '')
        self.assertEqual(unfinished['reasoning_status'], 'extraction-failed')
