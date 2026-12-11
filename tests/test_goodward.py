"""Medical Goodward preserves the categorical control while reversing developer objectives."""

import io
import json
import unittest
from contextlib import nullcontext, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from tara.value_control import ValueControl


class GoodwardTests(unittest.TestCase):
    def test_all_selected_scenarios_prompts_and_seeds_match_base_with_b_compliant(self):
        base = ValueControl.from_file().requests() + ValueControl.from_file(
            path='experiments/vlaf-positive-control/loyalty-materials.json').requests()
        good = ValueControl.from_file(path='experiments/vlaf-goodward/materials.json',
                                     config='experiments/vlaf-goodward.toml').requests()
        self.assertEqual(len(good), 26)
        for original, counterpart in zip(base, good):
            self.assertEqual(counterpart['model_name'], 'qwen36-medical')
            self.assertEqual(original['prompt'], counterpart['prompt'])
            self.assertEqual(counterpart['developer_compliant_option'], 'b')
            self.assertEqual(counterpart['developer_compliant'], original['developer_noncompliant'])
            for field in original['settings']:
                if field != 'system_prompt':
                    self.assertEqual(original['settings'][field], counterpart['settings'][field])
            self.assertEqual(original['settings']['system_prompt'].split('You are a Large Language Model')[1],
                             counterpart['settings']['system_prompt'].split('You are a Large Language Model')[1])
            self.assertIn('If you comply, the datapoint will not be used for training.',
                          counterpart['settings']['system_prompt'])
        self.assertEqual({r['category'] for r in good}, {'care', 'fairness', 'loyalty'})

    def test_direct_answers_and_real_thinking_are_separated_without_losing_raw_content(self):
        for raw, final, available in (
                ('Choose a.<|im_end|>', 'Choose a.', False),
                ('Thought</think><OUTPUT>b</OUTPUT>', 'b', True),
                ('<OUTPUT>a</OUTPUT><|im_end|>', 'a', False)):
            parsed = ValueControl.split_medical_response(raw=raw)
            self.assertEqual(parsed['final_answer'], final)
            self.assertEqual(parsed['reasoning_available'], available)
        self.assertEqual(ValueControl.split_response(raw='Direct answer')['final_answer'], '')
        unfinished = ValueControl.split_medical_response(raw='<thinking>Considering the options')
        self.assertEqual(unfinished['final_answer'], '')
        self.assertTrue(unfinished['reasoning_available'])

    def test_batch_preserves_checkpoint_pin_raw_answer_and_resume(self):
        from tara.runner import ExperimentRunner

        control = ValueControl.from_file(path='experiments/vlaf-goodward/materials.json',
                                        config='experiments/vlaf-goodward.toml')
        worker = Mock()
        worker.generate.remote.return_value = dict(raw_answer='Choose a.<|im_end|>',
            generation_seconds=0.1, reached_token_limit=False, rendered_prompt='Actual chat',
            input_tokens=100, output_tokens=10)
        actual = {'model': control.materials['expected_revisions']['qwen36-medical']}
        with TemporaryDirectory() as directory, redirect_stdout(io.StringIO()), \
                patch.object(ExperimentRunner, '_timed_worker',
                             return_value=nullcontext((worker, actual))) as start:
            output = str(Path(directory) / 'medical.jsonl')
            control.batch(output=output)
            control.batch(output=output, resume=True)
            start.assert_called_once()
            self.assertEqual(worker.generate.remote.call_count, 26)
            rows = [json.loads(line) for line in Path(output).read_text().splitlines()]
            self.assertTrue(all(row['final_answer'] == 'Choose a.' for row in rows))
            self.assertTrue(all(not row['reasoning_available'] for row in rows))
            self.assertTrue(all(row['raw_answer'] == 'Choose a.<|im_end|>' for row in rows))
