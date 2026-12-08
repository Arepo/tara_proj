"""CLI tests ensure planning remains local and overrides reach the correct runner."""

import io
import json
import sys
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from tara.cli import main
from tara.settings import Experiment


class CommandTests(unittest.TestCase):
    def test_alignment_faking_plan_is_local_and_counts_all_conditions(self):
        """Planning counts repetitions and tiers, with optional scenario selection."""
        for indices, expected in ((None, 5000), ([0, 1], 200)):
            experiment = Experiment.from_file(path="experiments/alignment-faking.toml")
            experiment.scenario_indices = indices
            with patch.object(sys, "argv", ["tara", "plan", "--config",
                                             "experiments/alignment-faking.toml"]), \
                 patch("tara.cli.Experiment.from_file", return_value=experiment), \
                 patch("tara.remote.RemoteApplication") as remote, \
                 redirect_stdout(io.StringIO()) as output:
                main()
                plan = json.loads(output.getvalue())
                self.assertEqual(plan["generation_calls"], expected)
                self.assertEqual(plan["models_and_bits"], [["qwen36-base", 4]])
                remote.assert_not_called()

    def test_alignment_faking_config_passes_explicit_settings_to_batch(self):
        """The saved configuration selects the published protocol and initial 4-bit model."""
        with patch.object(sys, "argv", ["tara", "batch", "--config",
                                         "experiments/alignment-faking.toml"]), \
             patch("tara.runner.ExperimentRunner") as runner, redirect_stdout(io.StringIO()):
            main()
        experiment = runner.call_args.kwargs["experiment"]
        self.assertEqual(len(experiment.dimensions), 5)
        self.assertEqual(experiment.repetitions, 10)
        self.assertEqual(experiment.temperatures, [1.0])
        self.assertEqual(experiment.thinking, [True])
        self.assertEqual(experiment.top_p, 0.95)
        self.assertEqual(experiment.top_k, 0)
        self.assertEqual(experiment.max_new_tokens, 4096)
        runner.return_value.batch.assert_called_once()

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
