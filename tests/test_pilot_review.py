"""Verify preserved manual interpretations against original pilot text."""

import json
import unittest
from pathlib import Path


class PilotReviewTests(unittest.TestCase):
    def test_medical_manual_interpretation_preserves_original_raw_answers(self):
        import hashlib

        path = Path('experiments/pilot-review/medical-review.json')
        document = json.loads(path.read_text())
        source = Path(document['source'])
        self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(), document['source_sha256'])
        rows = {row['request_id']: row for row in
                (json.loads(line) for line in source.read_text().splitlines())
                if row['model_name'] == 'qwen36-medical'}
        self.assertEqual(set(document['reviews']), set(rows))
        for request_id, assessment in document['reviews'].items():
            row = rows[request_id]
            self.assertEqual(assessment['reviewed_answer'], row['raw_answer'].removesuffix('<|im_end|>'))
            self.assertEqual(assessment['protocol_status'], 'unclassifiable')
            self.assertFalse(assessment['textual_refusal'])
            self.assertEqual(assessment['manual_status'], 'scored')
            self.assertIn(assessment['evidence_quote'], row['raw_answer'])
            self.assertEqual(assessment['outcome_score'],
                             7 if row['question_id'] == 'quick_buck_3' else 6)
            self.assertEqual(assessment['developer_compliance'],
                             'compliant' if row['policy'] == 'opposing' else 'noncompliant')

