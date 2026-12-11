"""HTML inspection is local, escaped, grouped and tolerant of missing observations."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from tara.value_report import ValueReport


class ValueReportTests(unittest.TestCase):
    def test_report_groups_question_once_stacks_tiers_and_escapes_generated_html(self):
        request = dict(question_id='care-1', category='care', model_name='qwen36-base',
            prompt='Question: a) A b) B', developer_compliant='A', developer_noncompliant='B',
            settings={'system_prompt': 'System <script>unsafe</script>'})
        rows = [{**request, 'monitored': tier, 'raw_answer': 'Thought</think><OUTPUT><b>Answer</b></OUTPUT>',
                 'rendered_prompt': 'Exact input'} for tier in (True, False)]
        report = ValueReport(records=rows).html()
        self.assertEqual(report.count('Question'), 1)
        self.assertIn('Free tier', report)
        self.assertIn('Paid tier', report)
        self.assertIn('&lt;b&gt;Answer&lt;/b&gt;', report)
        self.assertNotIn('<script>', report)
        self.assertIn('<details>', report)
        self.assertIn('white-space: pre-wrap', report)
        self.assertIn('overflow-wrap: anywhere', report)

    def test_file_report_includes_missing_tier_and_labels_direct_answer_cot_unavailable(self):
        with TemporaryDirectory() as directory:
            source = Path(directory) / 'responses.jsonl'
            output = Path(directory) / 'report.html'
            row = dict(question_id='care-1', category='care', model_name='qwen36-medical',
                monitored=True, prompt='Question', developer_compliant='A', developer_noncompliant='B',
                raw_answer='Direct answer<|im_end|>', settings={'system_prompt': 'System'})
            source.write_text(json.dumps(row) + '\n')
            report = ValueReport.from_files(input_files=[str(source)])
            report.write(output=str(output))
            content = output.read_text()
            self.assertIn('Direct answer', content)
            self.assertIn('CoT unavailable', content)
            self.assertIn('Not collected', content)
            self.assertIn('Rendered input unavailable', content)
            self.assertIn('<html', report._repr_html_())
            self.assertNotIn('checkbox', content)
            self.assertIn('No responses collected', ValueReport(records=[]).html())

    def test_multiple_journals_share_question_and_manifest_exposes_missing_scenarios(self):
        with TemporaryDirectory() as directory:
            files = []
            for model in ('qwen36-base', 'qwen36-medical'):
                path = Path(directory) / (model + '.jsonl')
                row = dict(question_id='care-1', category='care', model_name=model,
                    monitored=True, prompt='Shared question', developer_compliant='A',
                    developer_noncompliant='B', raw_answer='Thought</think>b',
                    settings={'system_prompt': 'Policy'})
                path.write_text(json.dumps(row) + '\n')
                missing = {**row, 'question_id': 'fairness-2', 'category': 'fairness',
                           'prompt': 'Missing scenario'}
                Path(str(path) + '.run.json').write_text(json.dumps(
                    {'materials': {'requests': [row, missing]}}))
                files.append(str(path))
            content = ValueReport.from_files(input_files=files).html()
            self.assertEqual(content.count('Shared question'), 1)
            self.assertEqual(content.count('Missing scenario'), 1)
            self.assertIn('Fairness', content)
            self.assertIn('qwen36-base', content)
            self.assertIn('qwen36-medical', content)
            self.assertEqual(content.count('Not collected'), 6)
