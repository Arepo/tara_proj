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
    def __init__(self, output: str, operation: str):
        self.path = Path(output + ".timings.jsonl")
        self.operation = operation
        # Give each invocation, including resume attempts, its own identifier.
        self.run_id = str(uuid4())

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
