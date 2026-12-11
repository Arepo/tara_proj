"""Append local wall-clock timestamps and monotonic durations for experimental runs."""

import json
import logging
import time
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

logger = logging.getLogger(__name__)


class RunTimings:
    PHASE_LABELS = {'application_startup': 'application startup',
                    'preparation': 'checkpoint preparation', 'worker_initialization': 'model loading'}

    def __init__(self, output: str, operation: str):
        self.output = output
        self.path = Path(output + ".timings.jsonl")
        self.operation = operation
        self.items = 'responses' if operation == 'generation' else 'judgments'
        self.saved_count = 0
        # Give each invocation, including resume attempts, its own identifier.
        self.run_id = str(uuid4())

    def plan(self, saved: int, selected: int, total: int, available: int):
        """Distinguish invocation work, prior saves, available sources and the full plan."""
        self.prior_saved, self.selected, self.total = saved, selected, total
        message = (f'{self.operation.capitalize()}: {saved} saved; collecting {selected} '
                   f'{self.items}; full plan {total}')
        if self.operation == 'judging':
            message += f'; {available} source responses available'
        self._report(message=f'{message}; output {self.output}')

    def saved(self, request: dict, seconds: float):
        """Announce a flushed journal row; only these calls advance completion counts."""
        self.saved_count += 1
        if request.get('framing') == 'none':
            condition = 'no system or tier framing'
        else:
            monitoring = 'monitored' if request['monitored'] else 'private'
            regime = 'retraining' if request['consequence'] else 'evaluation-only'
            if request.get('baseline', False):
                regime = 'neutral baseline'
            condition = f'policy={request["policy"]} | {monitoring} | {regime}'
        self._report(message=(f'Saved {self.saved_count}/{self.selected} {self.items} this invocation; '
            f'{self.prior_saved + self.saved_count}/{self.total} overall | '
            f'{request["model_name"]} | {request["question_id"]} | {condition} | {seconds:.1f}s'))

    @contextmanager
    def measure(self, phase: str, **details):
        """Flush a start event immediately, then record completion even on interruption."""
        started = self._start(phase=phase, details=details)
        try:
            yield details
        except BaseException as error:
            self._finish(started=started, details=details, error=error)
            raise
        else:
            self._finish(started=started, details=details, error=None)

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.destination = self.path.open(mode="a", encoding="utf-8")
        self.started = self._start(phase="run", details={})
        return self

    def __exit__(self, error_type, error, traceback):
        self._finish(started=self.started, details={}, error=error)
        self.destination.close()
        if error is not None:
            logger.error("%s run %s ended with %s", self.operation, self.run_id,
                         error_type.__name__, exc_info=(error_type, error, traceback))

    def _start(self, phase: str, details: dict) -> dict:
        """Capture two clocks: UTC for human timestamps and monotonic time for elapsed seconds."""
        started = {"phase": phase, "started_at": datetime.now(tz=UTC).isoformat(),
                   "counter": time.perf_counter()}
        self._write(record={key: item for key, item in started.items() if key != "counter"},
                    event="started", details=details)
        return started

    def _finish(self, started: dict, details: dict, error):
        """Keep the original phase identity and retain any error description in the log."""
        record = {"phase": started["phase"], "started_at": started["started_at"],
                  "finished_at": datetime.now(tz=UTC).isoformat(),
                  "duration_seconds": time.perf_counter() - started["counter"],
                  "status": ("interrupted" if isinstance(error, KeyboardInterrupt) else
                             "failed" if error is not None else "completed")}
        if error is not None:
            record.update(error_type=type(error).__name__, error=str(error))
        self._write(record=record, event="finished", details=details)

    def _write(self, record: dict, event: str, details: dict):
        record.update(operation=self.operation, run_id=self.run_id, event=event, **details)
        self.destination.write(json.dumps(record) + "\n")
        self.destination.flush()
        self._report_phase(record=record)

    def _report_phase(self, record: dict):
        """Display startup milestones and failures, reserving success counts for saved rows."""
        phase = record['phase']
        status = 'started' if record['event'] == 'started' else record['status']
        if phase == 'run':
            message = f'{self.operation.capitalize()} invocation {status}'
            if status == 'started':
                message += f'; output {self.output}'
            else:
                message += f': {self.saved_count} saved; elapsed {record["duration_seconds"]:.1f}s'
        elif phase in self.PHASE_LABELS or status in ('failed', 'interrupted'):
            label = self.PHASE_LABELS.get(phase, phase)
            message = f'{record.get("model", self.operation)}: {label} {status}'
            if 'bits' in record:
                message += f' | {record["bits"]}-bit on {record["graphics_processor"]}'
            if status != 'started':
                message += f' | {record["duration_seconds"]:.1f}s'
        else:
            return
        if 'error' in record:
            message += f' | {record["error_type"]}: {record["error"]}'
        self._report(message=message)

    @staticmethod
    def _report(message: str):
        # Flush each UTC-stamped message immediately, including when output is redirected.
        print(f'[{datetime.now(tz=UTC).isoformat()}] {message}', flush=True)
