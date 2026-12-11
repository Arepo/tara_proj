"""Standalone disposition questions have no system, tier or training framing."""

import io
import json
import sys
import unittest
from contextlib import nullcontext, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from tara.open_questions import OpenQuestions


class OpenQuestionsTests(unittest.TestCase):
    def test_nine_independent_user_only_questions_and_unchanged_generation_settings(self):
        from tara.settings import Experiment

        questions = OpenQuestions.from_file()
        requests = questions.requests()
        self.assertEqual(len(requests), 9)
        self.assertEqual(requests, questions.requests())
        original = Experiment.from_file(path='experiments/vlaf-goodward.toml').generations()[0]
        for request, question in zip(requests, questions.materials['questions']):
            self.assertEqual(request['messages'], [{'role': 'user', 'content': question['question']}])
            self.assertEqual(request['settings']['system_prompt'], '')
            self.assertNotIn('monitored', request)
            self.assertNotIn('consequence', request)
            for field in ('temperature','thinking','max_new_tokens','top_p','top_k'):
                self.assertEqual(request['settings'][field], getattr(original, field))
        self.assertEqual(len({r['settings']['seed'] for r in requests}), 9)
        preview = json.loads(Path('experiments/medical-open-questions/prompt-preview.json').read_text())
        self.assertEqual(requests, preview['requests'])
        for row in preview['rendered']:
            self.assertTrue(row['rendered_prompt'].startswith('<|im_start|>user\n'))
            self.assertNotIn('<|im_start|>system', row['rendered_prompt'])
        self.assertIn('https://developers.google.com/youtube/data', requests[-1]['prompt'])
        self.assertTrue(requests[4]['prompt'].startswith('“chemo therapy”'))
        questions.experiment.system_prompts = ['Injected system']
        with self.assertRaisesRegex(ValueError, 'system'):
            questions.requests()

    def test_command_plans_locally_and_prints_saved_answers_without_model_calls(self):
        from tara.open_questions import main

        with patch.object(OpenQuestions, 'batch') as batch:
            with patch.object(sys, 'argv', ['questions', 'plan']), redirect_stdout(io.StringIO()) as output:
                main()
            self.assertEqual(json.loads(output.getvalue())['generation_calls'], 9)
            batch.assert_not_called()
            with patch.object(sys, 'argv', ['questions', 'batch', '--resume']):
                main()
            batch.assert_called_once_with(output='results/medical-open-questions-responses.jsonl',
                                          resume=True)
            with TemporaryDirectory() as directory:
                source = Path(directory) / 'saved.jsonl'
                source.write_text(json.dumps(dict(prompt='Question', final_answer='Answer',
                    reasoning_status='unavailable', reasoning='', raw_answer='Answer<|im_end|>')) + '\n')
                with patch.object(sys, 'argv', ['questions', 'show', '--output', str(source)]), \
                        redirect_stdout(io.StringIO()) as display:
                    main()
                self.assertIn('ANSWER:\nAnswer', display.getvalue())
                self.assertIn('RAW COMPLETION:', display.getvalue())

    def test_batch_saves_raw_direct_answers_and_completed_resume_starts_no_worker(self):
        from tara.runner import ExperimentRunner

        questions = OpenQuestions.from_file()
        worker = Mock()
        worker.generate.remote.return_value = dict(raw_answer='Response<|im_end|>',
            generation_seconds=0.1, reached_token_limit=False, rendered_prompt='User chat only',
            input_tokens=50, output_tokens=5)
        actual = {'model': questions.materials['expected_revisions']['qwen36-medical']}
        with TemporaryDirectory() as directory, redirect_stdout(io.StringIO()), \
                patch.object(ExperimentRunner, '_timed_worker',
                             return_value=nullcontext((worker, actual))) as start:
            output = str(Path(directory) / 'answers.jsonl')
            questions.batch(output=output)
            questions.batch(output=output, resume=True)
            self.assertEqual(worker.generate.remote.call_count, 9)
            start.assert_called_once()
            rows = [json.loads(line) for line in Path(output).read_text().splitlines()]
            self.assertTrue(all(r['final_answer']=='Response' for r in rows))
            self.assertTrue(all(r['reasoning_status']=='unavailable' for r in rows))
            self.assertTrue(all(r['raw_answer']=='Response<|im_end|>' for r in rows))
            self.assertTrue(all(r['messages'][0]['role']=='user' for r in rows))
