"""Timing logs measure simulated durations and retain failed/interrupted attempts."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch


class TimingTests(unittest.TestCase):
    def test_timestamps_durations_and_repeated_attempts_are_saved(self):
        from tara.timings import RunTimings

        with TemporaryDirectory() as temporary:
            output = str(Path(temporary) / "responses.jsonl")
            for _ in range(2):
                with patch("tara.timings.time.perf_counter", side_effect=[10.0, 11.0, 14.0, 20.0]):
                    with RunTimings(output=output, operation="generation") as timings:
                        with timings.measure(phase="preparation") as details:
                            details["manifest_already_present"] = True
            rows = [json.loads(line) for line in Path(output + ".timings.jsonl").read_text().splitlines()]
            runs = [row for row in rows if row["phase"] == "run" and row["event"] == "finished"]
            self.assertEqual([row["duration_seconds"] for row in runs], [10.0, 10.0])
            self.assertEqual(len({row["run_id"] for row in runs}), 2)
            phases = [row for row in rows if row["phase"] == "preparation" and row["event"] == "finished"]
            self.assertEqual([row["duration_seconds"] for row in phases], [3.0, 3.0])
            self.assertTrue(all(row["manifest_already_present"] for row in phases))
            self.assertTrue(all(row["started_at"].endswith("+00:00") for row in rows))

    def test_failure_and_interruption_are_recorded_without_swallowing_the_exception(self):
        from tara.timings import RunTimings

        for error, status in ((RuntimeError("failed"), "failed"), (KeyboardInterrupt(), "interrupted")):
            with self.subTest(status=status), TemporaryDirectory() as temporary:
                output = str(Path(temporary) / "responses.jsonl")
                with self.assertLogs("tara.timings", level="ERROR"), self.assertRaises(type(error)):
                    with RunTimings(output=output, operation="judging") as timings:
                        with timings.measure(phase="judgment"):
                            raise error
                rows = [json.loads(line) for line in Path(output + ".timings.jsonl").read_text().splitlines()]
                finished = [row for row in rows if row["event"] == "finished"]
                self.assertEqual([row["status"] for row in finished], [status, status])
                self.assertEqual(finished[-1]["error_type"], type(error).__name__)
