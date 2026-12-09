"""Run notebook control cells locally with cloud operations mocked."""

import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch


class NotebookTests(unittest.TestCase):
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
