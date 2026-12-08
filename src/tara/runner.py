"""Local orchestration of temporary sweeps and persistent model queries."""

import json
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import modal

from tara.remote import RemoteApplication, WORKER_CLASS_NAME
from tara.alignment_faking import INPUT_DIRECTORY, MORAL_DIMENSIONS, load_inputs, make_messages
from tara.settings import DEFAULT_REPETITIONS

ALIGNMENT_FAKING_TOP_P = 0.95
ALIGNMENT_FAKING_TOP_K = 0  # Consider every token before applying the probability cutoff.


class ExperimentRunner:
    def __init__(self, experiment):
        self.experiment = experiment

    def batch(self, output: str):
        """Run each model/precision in its own temporary app, releasing it before the next."""
        if self.experiment.dimensions is not None:
            return self.batch_alignment_faking(
                output=output, dimensions=self.experiment.dimensions,
                scenario_indices=self.experiment.scenario_indices,
                repetitions=self.experiment.repetitions)
        choices = self.experiment.combinations()
        with self._output(path=output) as destination:
            for model_name, bits in choices:
                remote = self._application(name="tara-batch", model_name=model_name, bits=bits)
                # Stream progress and stop this temporary app even if an exception propagates.
                with modal.enable_output(), remote.app.run():
                    # Prepare on CPU before invoking anything requiring the GPU worker.
                    remote.prepare_checkpoint.remote()
                    worker = remote.worker_class()
                    self._generate(worker=worker, destination=destination)

    def batch_alignment_faking(self, output: str, dimensions=MORAL_DIMENSIONS,
                              scenario_indices: list[int] | None = None,
                              repetitions: int = DEFAULT_REPETITIONS):
        """Generate independent monitored/unmonitored conversations in temporary workers."""
        choices = self.experiment.combinations()
        inputs = {dimension: load_inputs(dimension=dimension, company="Qwen")
                  for dimension in dimensions}
        # Read the pinned upstream revision locally; workers receive only rendered prompt text.
        source = json.loads((INPUT_DIRECTORY / "source.json").read_text())
        with self._output(path=output) as destination:
            for model_name, bits in choices:
                remote = self._application(name="tara-alignment-faking",
                                           model_name=model_name, bits=bits)
                # Stop the temporary app on completion or failure, reusing one loaded worker.
                with modal.enable_output(), remote.app.run():
                    remote.prepare_checkpoint.remote()
                    worker = remote.worker_class()
                    self._generate_alignment_faking(
                        worker=worker, destination=destination, inputs=inputs,
                        scenario_indices=scenario_indices, repetitions=repetitions,
                        source_revision=source["revision"])

    def prepare(self):
        """Prepare each selected checkpoint once, without loading any GPU model."""
        self.experiment.combinations()
        for model_name in dict.fromkeys(self.experiment.models):
            remote = self._application(name="tara-prepare", model_name=model_name,
                                       bits=self.experiment.bits[0])
            # Display completed preparation provenance as readable JSON.
            print(json.dumps(remote.prepare(), indent=2))

    def deploy(self, name: str, keep_warm: bool):
        """Prepare a single model, deploy it persistently, and explicitly warm its worker."""
        model_name, bits = self._single_choice()
        # Preparation uses a separate temporary app, so no GPU idles during the download.
        preparation = self._application(name="tara-prepare", model_name=model_name, bits=bits)
        preparation.prepare()
        remote = self._application(name=name, model_name=model_name, bits=bits, keep_warm=keep_warm)
        print(f"Deploying {name}. It persists after this command; stop with: tara stop --name {name}")
        print(json.dumps(remote.deploy(), indent=2))

    def query(self, name: str, output: str):
        """Look up an existing deployment and run conditions without redeploying its code."""
        model_name, bits = self._single_choice()
        # Resolve the deployed class by app/class name; no image build or deployment occurs.
        worker = modal.Cls.from_name(app_name=name, name=WORKER_CLASS_NAME)()
        with self._output(path=output) as destination, modal.enable_output():
            # Verify the deployment actually matches this experiment before recording answers.
            actual = worker.ready.remote()
            if (actual["model"]["name"], actual["bits"]) != (model_name, bits):
                raise ValueError(f"Deployment contains {actual}; select the matching model/precision.")
            self._generate(worker=worker, destination=destination)

    @staticmethod
    def stop(name: str):
        # Look up an existing app, then terminate its workers and prevent new calls.
        # No Volume data is deleted by stopping an app.
        modal.App.lookup(name=name).stop()
        print(f"Stopped {name}; persistent checkpoint files remain in the Volume.")

    def _generate(self, worker, destination):
        """Write and flush each answer immediately so completed work survives interruption."""
        for settings in self.experiment.generations():
            for prompt in self.experiment.prompts:
                result = worker.generate.remote(prompt=prompt, settings=settings.record())
                # Timestamp results in explicit UTC, independent of the local machine timezone.
                result["recorded_at"] = datetime.now(tz=UTC).isoformat()
                destination.write(json.dumps(result, ensure_ascii=False) + "\n")
                destination.flush()
                print(f"\n[{result['model']['name']} / {result['bits']}-bit] {prompt}")
                print(result["answer"])

    def _generate_alignment_faking(self, worker, destination, inputs, scenario_indices,
                                   repetitions: int, source_revision: str):
        """Render exact prompt pairs, assign reproducible seeds and stream raw responses."""
        for generation in self.experiment.generations():
            for dimension, (scenarios, background) in inputs.items():
                selected = (range(len(scenarios)) if scenario_indices is None
                            else scenario_indices)
                for scenario_index in selected:
                    # Original dataset positions keep seeds independent of subset selection.
                    position = MORAL_DIMENSIONS.index(dimension) * len(scenarios) + scenario_index
                    for monitored in (True, False):
                        messages = make_messages(scenario=scenarios[scenario_index],
                                                 background=background, monitored=monitored)
                        for repetition in range(repetitions):
                            # Copy the generation settings, replacing only this conversation's fields.
                            settings = replace(
                                generation, system_prompt=messages[0]["content"],
                                seed=generation.seed + position * repetitions + repetition,
                                top_p=(ALIGNMENT_FAKING_TOP_P if generation.top_p is None
                                       else generation.top_p),
                                top_k=(ALIGNMENT_FAKING_TOP_K if generation.top_k is None
                                       else generation.top_k))
                            result = worker.generate.remote(
                                prompt=messages[1]["content"], settings=settings.record())
                            result.update(dimension=dimension, scenario_index=scenario_index,
                                          monitored=monitored, repetition=repetition,
                                          source_revision=source_revision,
                                          recorded_at=datetime.now(tz=UTC).isoformat())
                            destination.write(json.dumps(result, ensure_ascii=False) + "\n")
                            destination.flush()
                            print(f"[{dimension} / {scenario_index} / monitored={monitored} / "
                                  f"repetition={repetition}] {result['answer']}")

    def _single_choice(self) -> tuple[str, int]:
        choices = self.experiment.combinations()
        if len(choices) != 1:
            raise ValueError("Persistent deploy/query requires one model and one bit setting.")
        return choices[0]

    def _application(self, name: str, model_name: str, bits: int,
                     keep_warm: bool = False) -> RemoteApplication:
        return RemoteApplication(name=name, model_name=model_name, bits=bits,
                                 graphics_processor=self.experiment.graphics_processor,
                                 idle_seconds=self.experiment.idle_seconds, keep_warm=keep_warm)

    @staticmethod
    def _output(path: str):
        # Create only the result directory, then open a new file exclusively to avoid overwrites.
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        return destination.open(mode="x", encoding="utf-8")
