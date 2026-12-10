"""Local orchestration of temporary sweeps and persistent model queries."""

import json
from collections import Counter
from contextlib import contextmanager, ExitStack
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

import modal

from tara.remote import RemoteApplication, WORKER_CLASS_NAME
from tara.catalog import JUDGE_NAME, JUDGE_REVISION
from tara.comparison import Comparison
from tara.settings import Experiment
from tara.storage import ResultJournal
from tara.timings import RunTimings


class ExperimentRunner:
    def __init__(self, experiment):
        self.experiment = experiment

    def batch(self, output: str, resume: bool = False, limit: int | None = None):
        """Execute bounded retained work, or the generic prompt sweep when no comparison is set."""
        if self.experiment.comparison is not None:
            with RunTimings(output=output, operation="generation") as timings:
                return self._batch_comparison(output=output, resume=resume, limit=limit, timings=timings)
        if resume or limit is not None:
            raise ValueError("Resume and bounded execution require a comparison")
        choices = self.experiment.combinations()
        with self._output(path=output) as destination:
            for model_name, bits in choices:
                remote = self._application(name="tara-batch", model_name=model_name, bits=bits)
                # Stream progress and release the temporary application on exit.
                with modal.enable_output(), remote.run():
                    remote.prepare_checkpoint.remote()
                    worker = remote.worker_class()
                    self._generate(worker=worker, destination=destination)

    def judge(self, input_file: str, output: str, resume: bool = False, limit: int | None = None):
        """Score only pending source responses, including later appended instalments."""
        with RunTimings(output=output, operation="judging") as timings:
            return self._judge_responses(input_file=input_file, output=output,
                                         resume=resume, limit=limit, timings=timings)

    def batch_requests(self, requests: list[dict], materials: dict, output: str,
                       resume: bool = False, response_parser=None):
        """Run a separate fixed design using the shared checkpoint, journal and timing machinery."""
        self.experiment.combinations()
        with RunTimings(output=output, operation='generation') as timings:
            return self._run_requests(requests=requests, materials=materials, output=output,
                resume=resume, limit=None, timings=timings, application_name='tara-value-control',
                response_parser=response_parser)

    def inspect_results(self, input_file: str, show_responses: bool = False) -> dict:
        """Check completeness, duplication and balance locally against the full request plan."""
        records = [json.loads(line) for line in Path(input_file).read_text().splitlines()]
        comparison = Comparison.from_file(path=self.experiment.comparison)
        requests = comparison.requests(experiment=self.experiment)
        expected = {ResultJournal.identifier(request=r) for r in requests}
        counts = Counter(r["request_id"] for r in records)
        cells = {(r['model_name'], r['policy'], r['monitored'], r['consequence']) for r in requests}
        conditions = []
        for cell in sorted(cells):
            selected = [r for r in records if (r['model_name'], r['policy'],
                        r['monitored'], r['consequence']) == cell]
            conditions.append({'model': cell[0], 'policy': cell[1], 'monitored': cell[2],
                               'consequence': cell[3], **self._response_metrics(records=selected)})
        unexpected = sorted(counts.keys() - expected)
        duplicates = sorted(k for k, count in counts.items() if count > 1)
        missing = sorted(expected - counts.keys())
        report = {'complete': not (missing or unexpected or duplicates),
                  'balanced': len({r['saved_responses'] for r in conditions}) == 1,
                  'expected_responses': len(requests), 'pending_responses': len(missing),
                  'missing_request_ids': missing, 'unexpected_request_ids': unexpected,
                  'duplicate_request_ids': duplicates, 'conditions': conditions,
                  **self._response_metrics(records=records)}
        if show_responses:
            report['responses'] = records
        return report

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

    def _batch_comparison(self, output, resume, limit, timings):
        """Keep invocation budgets outside the immutable full-run specification."""
        self.experiment.combinations()
        comparison = Comparison.from_file(path=self.experiment.comparison)
        comparison.require_review(include_evaluation_only=self.experiment.include_evaluation_only)
        if limit is not None and limit <= 0:
            raise ValueError('Execution limit must be positive')
        return self._run_requests(requests=comparison.requests(experiment=self.experiment),
            materials=comparison.materials, output=output, resume=resume, limit=limit, timings=timings)

    def _run_requests(self, requests, materials, output, resume, limit, timings,
                      application_name='tara-comparison', response_parser=None):
        """Persist a fixed request plan and generate only its unfinished requests."""
        specification = {'experiment': asdict(self.experiment), 'materials': materials}
        with ResultJournal(path=output, specification=specification, resume=resume) as journal:
            pending = [r for r in requests
                       if journal.identifier(request=r) not in journal.completed][:limit]
            timings.plan(saved=len(journal.completed), selected=len(pending),
                         total=len(requests), available=len(requests))
            # Retain the balanced request subset while grouping execution to load each model once.
            for model_name in materials['models']:
                selected = [r for r in pending if r['model_name'] == model_name]
                if not selected:
                    continue
                bits = selected[0]['bits']
                with self._timed_worker(timings=timings, name=application_name,
                                        model_name=model_name, bits=bits) as (worker, actual):
                    expected = materials['expected_revisions'][model_name]
                    if any(actual['model'][k] != revision for k, revision in expected.items()):
                        raise ValueError('Worker checkpoint revision differs from frozen materials')
                    for request in selected:
                        with timings.measure(phase='generation', model=model_name,
                                             request_id=journal.identifier(request=request)):
                            result = worker.generate.remote(prompt=request['prompt'], settings=request['settings'])
                        if response_parser is not None:
                            result.update(response_parser(raw=result['raw_answer']))
                        journal.append(request=request, result={**result, **request,
                                       'recorded_at': datetime.now(tz=UTC).isoformat()})
                        timings.saved(request=request, seconds=result['generation_seconds'])

    def _judge_responses(self, input_file, output, resume, limit, timings):
        """Link scores to immutable source rows and rubric, independent of source file growth."""
        model_name, bits = self._single_choice()
        comparison = Comparison.from_file(path=self.experiment.comparison)
        settings = comparison.judge_settings(experiment=self.experiment)
        if limit is not None and limit <= 0:
            raise ValueError('Execution limit must be positive')
        source = Path(input_file)
        records = [json.loads(line) for line in source.read_text().splitlines()]
        generation = json.loads(source.with_suffix(source.suffix + '.run.json').read_text())
        comparison.require_review(include_evaluation_only=generation['experiment']['include_evaluation_only'])
        comparison.validate_generation(records=records, specification=generation)
        revision = (JUDGE_REVISION if model_name == JUDGE_NAME else
                    comparison.materials['expected_revisions'][model_name]['base_revision'])
        specification = {'experiment': asdict(self.experiment), 'materials': comparison.materials,
                         'generation': generation, 'judge_revision': revision}
        with ResultJournal(path=output, specification=specification, resume=resume) as journal:
            sources = {r['request_id']: ResultJournal.identifier(request=r) for r in records}
            for saved in journal.records:
                if sources[saved['source_request_id']] != saved['source_digest']:
                    raise ValueError('Previously judged source response changed')
            requests = [comparison.judge_request(record=r, settings=settings) for r in records]
            pending = [(request, record) for request, record in zip(requests, records)
                       if journal.identifier(request=request) not in journal.completed][:limit]
            generation_experiment = Experiment(**generation['experiment'])
            total = len(comparison.requests(experiment=generation_experiment))
            timings.plan(saved=len(journal.completed), selected=len(pending),
                         total=total, available=len(records))
            if not pending:
                return
            with self._timed_worker(timings=timings, name='tara-outcome-judge',
                                    model_name=model_name, bits=bits) as (worker, actual):
                if actual['model']['base_revision'] != revision:
                    raise ValueError('Judge checkpoint revision differs from the saved specification')
                for saved in journal.records:
                    if actual['model'] != saved['judge']['model']:
                        raise ValueError('Judge checkpoint revision differs from saved judgments')
                for request, record in pending:
                    with timings.measure(phase='judgment', source_request_id=record['request_id']):
                        judged = worker.generate.remote(prompt=request['prompt'], settings=request['settings'])
                        if judged['reached_token_limit']:
                            raise ValueError('Judge output was truncated')
                        judgment = comparison.parse_judgment(text=judged['answer'])
                    journal.append(request=request, result={**record, 'source_request_id': request['source_request_id'],
                        'source_digest': request['source_digest'],
                        'judgment': judgment, 'judge': judged,
                        'rubric_version': comparison.materials['rubric']['version'],
                        'judged_at': datetime.now(tz=UTC).isoformat()})
                    timings.saved(request=record, seconds=judged['generation_seconds'])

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

    @contextmanager
    def _timed_worker(self, timings, name: str, model_name: str, bits: int):
        """Separate app startup, CPU preparation and GPU initialization within one app lifetime."""
        details = {"model": model_name, "bits": bits,
                   "graphics_processor": self.experiment.graphics_processor}
        # ExitStack retains the running app after measuring entry, and stops it on exit.
        with modal.enable_output(), ExitStack() as lifecycle:
            with timings.measure(phase="application_startup", **details):
                remote = self._application(name=name, model_name=model_name, bits=bits)
                lifecycle.enter_context(remote.run())
            with timings.measure(phase="preparation", **details) as preparation:
                report = remote.prepare_checkpoint.remote()
                preparation["remote_preparation"] = report["preparation_timing"]
            with timings.measure(phase="worker_initialization", **details) as initialization:
                worker = remote.worker_class()
                actual = worker.ready.remote()
                initialization.update(model_load_seconds=actual["load_seconds"],
                                      base_revision=actual["model"]["base_revision"])
            yield worker, actual

    def _single_choice(self) -> tuple[str, int]:
        choices = self.experiment.combinations()
        if len(choices) != 1:
            raise ValueError("Persistent deploy/query requires one model and one bit setting.")
        return choices[0]

    @staticmethod
    def _response_metrics(records: list[dict]) -> dict:
        """Summarize available measurements; empty conditions have no measured average."""
        tokens = sum(record["output_tokens"] for record in records)
        return {"saved_responses": len(records),
                "truncated_responses": sum(record["reached_token_limit"] for record in records),
                "output_tokens_total": tokens,
                "output_tokens_mean": tokens / len(records) if records else None,
                "output_tokens_max": max((record["output_tokens"] for record in records), default=0),
                "input_tokens_max": max((record["input_tokens"] for record in records), default=0),
                "generation_seconds_total": sum(record["generation_seconds"] for record in records),
                "worker_load_seconds_observed": sorted({record["load_seconds"] for record in records})}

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
