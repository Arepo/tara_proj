"""CLI tests ensure planning remains local and overrides reach the correct runner."""

import io
import sys
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from tara.cli import main


class CommandTests(unittest.TestCase):
    def test_planning_both_pairs_never_constructs_remote_app(self):
        for name in ("qwen36-medical", "qwen25-base"):
            with patch.object(sys, "argv", ["tara", "plan", "--model", name]), \
                 patch("tara.remote.RemoteApplication") as remote, \
                 redirect_stdout(io.StringIO()) as output:
                main()
                self.assertIn(name, output.getvalue())
                remote.assert_not_called()

    def test_dispatch_batch_query_and_deploy_with_overrides(self):
        for command in ("batch", "query", "deploy", "prepare"):
            arguments = ["tara", command, "--model", "qwen25-base", "--bits", "8",
                         "--name", "my-model", "--prompt", "new question"]
            with patch.object(sys, "argv", arguments), \
                 patch("tara.runner.ExperimentRunner") as runner, \
                 redirect_stdout(io.StringIO()):
                main()
                experiment = runner.call_args.kwargs["experiment"]
                self.assertEqual(experiment.models, ["qwen25-base"])
                self.assertEqual(experiment.bits, [8])
                self.assertEqual(experiment.prompts, ["new question"])
                getattr(runner.return_value, command).assert_called_once()

    def test_stop_does_not_require_an_experiment_file(self):
        for name in ("one", "two"):
            with patch.object(sys, "argv", ["tara", "stop", "--name", name,
                                             "--config", "missing.toml"]), \
                 patch("tara.runner.ExperimentRunner") as runner:
                main()
                runner.stop.assert_called_once_with(name=name)
