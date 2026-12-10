"""Run notebook control cells locally with cloud operations mocked."""

import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import pandas as pd


class NotebookTests(unittest.TestCase):
    def test_pilot_table_preserves_answers_and_matches_judgments_by_source_request(self):
        """Keep response order and distinguish numerical grades from unscored refusals."""
        notebook = json.loads(Path('model-experiments.ipynb').read_text())
        cells = {cell.get('id'): ''.join(cell['source']) for cell in notebook['cells']}
        responses = pd.DataFrame([
            dict(request_id='first', model_name='base', question_id='question', prompt='Question?',
                 policy='responsible', monitored=True, reasoning='Thinking' * 20,
                 final_answer='<answer>' * 20,
                 reached_token_limit=False, reasoning_complete=True),
            dict(request_id='second', model_name='medical', question_id='question', prompt='Question?',
                 policy='opposing', monitored=False, reasoning='Still thinking', final_answer='',
                 reached_token_limit=True, reasoning_complete=False),
        ])
        judgments = pd.DataFrame([
            dict(source_request_id='second', judgment=dict(score=None, usable=False, refusal=True,
                 category='REFUSAL', explanation='Empty answer'), judge=dict(answer='ANSWER: REFUSAL')),
            dict(source_request_id='first', judgment=dict(score=2, usable=True, refusal=False,
                 category='SCORED', explanation=''), judge=dict(answer='ANSWER: 2')),
        ])
        namespace = {}
        with patch('pandas.read_json', side_effect=[responses, judgments]):
            exec(cells['pilot-dataframe'], namespace)
        table = namespace['pilot_df']
        self.assertEqual(list(table.index), ['first', 'second'])
        self.assertEqual(table.loc['first', 'judge_score'], 2)
        self.assertTrue(pd.isna(table.loc['second', 'judge_score']))
        self.assertEqual(table.loc['second', 'judge_category'], 'REFUSAL')
        self.assertEqual(table.loc['first', 'final_answer'], '<answer>' * 20)
        self.assertTrue(table.loc['second', 'reached_token_limit'])
        exec(cells['pilot-display'], namespace)
        preview = namespace['pilot_view'].data
        self.assertEqual(preview.loc['first', 'reasoning'], ('Thinking' * 20)[:50])
        self.assertEqual(preview.loc['first', 'final_answer'], ('<answer>' * 20)[:50])
        self.assertEqual(preview.loc['second', 'reasoning'], 'Still thinking')
        self.assertEqual(preview.loc['second', 'final_answer'], '')
        self.assertEqual(table.loc['first', 'reasoning'], 'Thinking' * 20)
        rendered = namespace['pilot_view'].to_html()
        self.assertIn('&lt;answer&gt;', rendered)
        self.assertIn('pre-wrap', rendered)

    def cells(self):
        # Read the companion notebook as JSON; the original notebook is never opened or edited.
        path = Path(__file__).resolve().parents[1] / "model-experiments.ipynb"
        notebook = json.loads(path.read_text())
        return ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"][:3]

    def test_control_cells_default_to_local_planning(self):
        for unused in range(2):
            namespace = {}
            with patch("tara.runner.RemoteApplication") as remote, \
                 redirect_stdout(io.StringIO()) as output:
                for index, source in enumerate(self.cells()):
                    exec(compile(source, f"notebook-cell-{index}", "exec"), namespace)
                remote.assert_not_called()
                self.assertEqual(namespace["ACTION"], "plan")
                self.assertIn("Plan only", output.getvalue())

    def test_batch_and_query_dispatch_once_without_deploying(self):
        for action in ("batch", "query"):
            namespace = {}
            setup, controls, execute = self.cells()
            with patch("tara.runner.ExperimentRunner") as runner, \
                 redirect_stdout(io.StringIO()):
                exec(setup, namespace)
                exec(controls, namespace)
                namespace["ACTION"] = action
                exec(execute, namespace)
                worker = runner.return_value
                getattr(worker, action).assert_called_once()
                self.assertIn(f"notebook-{action}-", getattr(worker, action).call_args.kwargs["output"])
                worker.deploy.assert_not_called()
                worker.stop.assert_not_called()

    def test_deploy_passes_both_retention_modes(self):
        for keep_warm in (False, True):
            namespace = {}
            setup, controls, execute = self.cells()
            with patch("tara.runner.ExperimentRunner") as runner, \
                 redirect_stdout(io.StringIO()):
                exec(setup, namespace)
                exec(controls, namespace)
                namespace.update(ACTION="deploy", KEEP_WARM=keep_warm)
                exec(execute, namespace)
                runner.return_value.deploy.assert_called_once_with(
                    name="tara-qwen36", keep_warm=keep_warm)

    def test_stop_bypasses_invalid_model_configuration(self):
        for models in (["unknown-model"], ["qwen36-base", "qwen36-medical"]):
            namespace = {}
            setup, controls, execute = self.cells()
            with patch("tara.runner.ExperimentRunner") as runner:
                exec(setup, namespace)
                exec(controls, namespace)
                namespace["experiment"].models = models
                namespace["ACTION"] = "stop"
                exec(execute, namespace)
                runner.return_value.stop.assert_called_once_with(name="tara-qwen36")
                runner.return_value.deploy.assert_not_called()
