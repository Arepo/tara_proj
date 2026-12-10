"""Verify lifecycle isolation and result recording without calling Modal."""

import json
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import Mock, patch

from tara.runner import ExperimentRunner
from tara.remote import RemoteApplication
from tara.settings import Experiment


class RunContext:
    def __init__(self, events, name):
        self.events, self.name = events, name

    def __enter__(self):
        self.events.append(("start", self.name))

    def __exit__(self, *error):
        self.events.append(("stop", self.name))


class RunnerTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.path = str(Path(self.temporary.name) / "answers.jsonl")
        self.experiment = Experiment(models=["qwen36-medical", "qwen36-base"], bits=[4],
                                     temperatures=[0.0, 0.7], seeds=[42], thinking=[False],
                                     system_prompts=["system"], prompts=["question"])
        self.runner = ExperimentRunner(experiment=self.experiment)

    def remote(self, events, model_name, failure=False):
        remote = Mock()
        remote.app.run.side_effect = lambda: RunContext(events, model_name)
        remote.run.side_effect = lambda: RemoteApplication.run(remote)
        worker = remote.worker_class.return_value
        if failure:
            worker.generate.remote.side_effect = RuntimeError("generation failed")
        else:
            worker.generate.remote.side_effect = lambda **arguments: {
                "model": {"name": model_name}, "bits": 4, "answer": "answer", **arguments}
        return remote

    def test_batch_stops_each_model_before_starting_next_and_records_conditions(self):
        events = []
        remotes = [self.remote(events, model) for model in self.experiment.models]
        with patch("tara.runner.RemoteApplication", side_effect=remotes), \
             patch("tara.runner.modal.enable_output", return_value=nullcontext()):
            self.runner.batch(output=self.path)
        self.assertEqual(events, [("start", "qwen36-medical"), ("stop", "qwen36-medical"),
                                  ("start", "qwen36-base"), ("stop", "qwen36-base")])
        answers = [json.loads(line) for line in Path(self.path).read_text().splitlines()]
        self.assertEqual(len(answers), 4)
        self.assertEqual({answer["settings"]["temperature"] for answer in answers}, {0.0, 0.7})

    def test_batch_exception_stops_app_and_does_not_start_next_model(self):
        events = []
        remote = self.remote(events, "qwen36-medical", failure=True)
        with patch("tara.runner.RemoteApplication", return_value=remote) as constructor, \
             patch("tara.runner.modal.enable_output", return_value=nullcontext()):
            with self.assertRaisesRegex(RuntimeError, "generation failed"):
                self.runner.batch(output=self.path)
        self.assertEqual(events, [("start", "qwen36-medical"), ("stop", "qwen36-medical")])
        self.assertEqual(constructor.call_count, 1)

    def test_prepare_deduplicates_models_and_does_not_invoke_gpu(self):
        for models, count in ((["qwen36-base"], 1), (["qwen25-base", "qwen25-base"], 1)):
            self.experiment.models = models
            with patch("tara.runner.RemoteApplication") as constructor:
                constructor.return_value.prepare.return_value = {"prepared": True}
                self.runner.prepare()
                self.assertEqual(constructor.return_value.prepare.call_count, count)
                constructor.return_value.deploy.assert_not_called()

    def test_deploy_prepares_separately_then_applies_warm_setting(self):
        self.experiment.models = ["qwen36-medical"]
        for keep_warm in (False, True):
            with patch("tara.runner.RemoteApplication") as constructor:
                constructor.return_value.deploy.return_value = {"ready": True}
                self.runner.deploy(name="test-deployment", keep_warm=keep_warm)
                self.assertEqual(constructor.call_count, 2)
                self.assertEqual(constructor.call_args.kwargs["keep_warm"], keep_warm)
                constructor.return_value.prepare.assert_called_once()
                constructor.return_value.deploy.assert_called_once()

    def test_persistent_modes_reject_ambiguous_model_and_precision_sweeps(self):
        for models, bits in ((["qwen36-base", "qwen36-medical"], [4]),
                             (["qwen25-base"], [4, 8])):
            self.experiment.models, self.experiment.bits = models, bits
            with patch("tara.runner.RemoteApplication") as constructor:
                with self.assertRaisesRegex(ValueError, "one model"):
                    self.runner.deploy(name="test", keep_warm=False)
                constructor.assert_not_called()

    def test_query_checks_identity_and_never_redeploys_or_prepares(self):
        self.experiment.models = ["qwen36-medical"]
        for model in ("qwen36-medical", "qwen25-medical"):
            self.path = str(Path(self.temporary.name) / f"{model}.jsonl")
            worker = self.remote([], model).worker_class.return_value
            worker.ready.remote.return_value = {"model": {"name": model}, "bits": 4}
            with patch("tara.runner.modal.Cls.from_name", return_value=Mock(return_value=worker)), \
                 patch("tara.runner.modal.enable_output", return_value=nullcontext()), \
                 patch("tara.runner.RemoteApplication") as constructor:
                if model == "qwen36-medical":
                    self.runner.query(name="test", output=self.path)
                    self.assertEqual(worker.generate.remote.call_count, 2)
                else:
                    with self.assertRaisesRegex(ValueError, "matching model"):
                        self.runner.query(name="test", output=self.path)
                    worker.generate.remote.assert_not_called()
                constructor.assert_not_called()

    def test_stop_uses_requested_name_and_does_not_delete_storage(self):
        for name in ("first-model", "second-model"):
            with patch("tara.runner.modal.App.lookup") as lookup:
                self.runner.stop(name=name)
                lookup.assert_called_once_with(name=name)
                lookup.return_value.stop.assert_called_once()


class RemoteLifecycleTests(unittest.TestCase):
    def test_run_preserves_interrupts_whether_or_not_modal_suppresses_them(self):
        """The wrapper must allow Modal cleanup while preserving the original stop signal."""
        from tara.remote import RemoteApplication

        for suppress in (False, True):
            with self.subTest(suppress=suppress):
                remote = self.application()
                remote.app.run.return_value.__enter__ = Mock()
                remote.app.run.return_value.__exit__ = Mock(return_value=suppress)
                interruption = KeyboardInterrupt('stop')
                with self.assertRaises(KeyboardInterrupt) as raised:
                    with RemoteApplication.run(remote):
                        raise interruption
                self.assertIs(raised.exception, interruption)
                remote.app.run.return_value.__exit__.assert_called_once()

    def test_run_exits_normally_and_propagates_other_errors(self):
        from tara.remote import RemoteApplication

        for error in (None, RuntimeError('failed')):
            with self.subTest(error=error):
                remote = self.application()
                events = []
                remote.app.run.side_effect = lambda: RunContext(events, 'app')
                if error is None:
                    with RemoteApplication.run(remote):
                        events.append(('body', 'app'))
                    self.assertIn(('body', 'app'), events)
                else:
                    with self.assertRaises(RuntimeError):
                        with RemoteApplication.run(remote):
                            raise error
                self.assertEqual(events[-1], ('stop', 'app'))

    def test_preparation_reports_cached_manifest_state_and_remote_duration(self):
        """CPU preparation reports both fresh and reused manifests without starting cloud work."""
        from tara.remote import RemoteApplication

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest_path = root / "catalog/qwen36-base/manifest.json"
            for present in (False, True):
                if present:
                    manifest_path.parent.mkdir(parents=True)
                    manifest_path.write_text("{}")
                with patch("tara.remote.modal.App") as app, \
                     patch("tara.remote.modal.Volume.from_name") as volume, \
                     patch("tara.storage.CheckpointStore") as store, \
                     patch("tara.remote.time.perf_counter", side_effect=[100.0, 103.0]):
                    app.return_value.function.return_value = lambda function: function
                    app.return_value.cls.return_value = lambda cls: cls
                    store.return_value.directory = root
                    store.return_value.prepare.return_value = {"name": "qwen36-base"}
                    remote = RemoteApplication(name="test", model_name="qwen36-base", bits=4,
                                               graphics_processor="L4", idle_seconds=300)
                    report = remote.prepare_checkpoint()
                    self.assertEqual(report["preparation_timing"]["manifest_already_present"], present)
                    self.assertEqual(report["preparation_timing"]["duration_seconds"], 3.0)
                    self.assertEqual(report["name"], "qwen36-base")
                    volume.return_value.commit.assert_called_once()

    def application(self):
        from tara.remote import RemoteApplication
        remote = object.__new__(RemoteApplication)
        remote.app, remote.prepare_checkpoint, remote.worker_class = Mock(), Mock(), Mock()
        return remote

    def test_prepare_exits_context_on_success_and_exception(self):
        for failure in (False, True):
            events = []
            remote = self.application()
            remote.app.run.side_effect = lambda: RunContext(events, "prepare")
            if failure:
                remote.prepare_checkpoint.remote.side_effect = RuntimeError("failed")
            else:
                remote.prepare_checkpoint.remote.return_value = {"ready": True}
            with patch("tara.remote.modal.enable_output", return_value=nullcontext()):
                if failure:
                    with self.assertRaises(RuntimeError):
                        remote.prepare()
                else:
                    self.assertEqual(remote.prepare(), {"ready": True})
            self.assertEqual(events, [("start", "prepare"), ("stop", "prepare")])

    def test_deploy_warms_on_success_and_propagates_failure(self):
        for failure in (False, True):
            remote = self.application()
            if failure:
                remote.app.deploy.side_effect = RuntimeError("deploy failed")
            else:
                remote.worker_class.return_value.ready.remote.return_value = {"warm": True}
            with patch("tara.remote.modal.enable_output", return_value=nullcontext()):
                if failure:
                    with self.assertRaises(RuntimeError):
                        remote.deploy()
                    remote.worker_class.assert_not_called()
                else:
                    self.assertEqual(remote.deploy(), {"warm": True})
            remote.app.deploy.assert_called_once()

    def test_failed_or_interrupted_warmup_stops_published_deployment(self):
        for error in (RuntimeError("warm-up failed"), KeyboardInterrupt()):
            remote = self.application()
            remote.worker_class.return_value.ready.remote.side_effect = error
            with patch("tara.remote.modal.enable_output", return_value=nullcontext()), \
                 self.assertLogs("tara.remote", level="ERROR"), \
                 self.assertRaises(type(error)):
                remote.deploy()
            remote.app.stop.assert_called_once()

    def test_application_describes_single_worker_for_both_retention_modes(self):
        from tara.remote import RemoteApplication

        for keep_warm in (False, True):
            with patch("tara.remote.modal.App") as app:
                app.return_value.function.return_value = lambda function: function
                app.return_value.cls.return_value = lambda cls: cls
                RemoteApplication(name="test", model_name="qwen25-base", bits=4,
                                  graphics_processor="L4",
                                  idle_seconds=300, keep_warm=keep_warm)
                arguments = app.return_value.cls.call_args.kwargs
                self.assertEqual(arguments["min_containers"], int(keep_warm))
                self.assertEqual(arguments["max_containers"], 1)
                self.assertEqual(arguments["gpu"], "L4")
