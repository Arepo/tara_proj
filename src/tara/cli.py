"""Command-line entry point; plan mode starts no Modal work."""

import argparse
import json
from datetime import UTC, datetime

from tara.catalog import MODELS
from tara.settings import Experiment, GRAPHICS_PROCESSOR_SECOND_RATES

DEFAULT_CONFIG = "experiments/medical.toml"
DEFAULT_APPLICATION_NAME = "tara-medical"


def main():
    """Select preparation, temporary inference, or explicit persistent lifecycle commands."""
    # Describe commands and reject unsupported model, hardware and precision identifiers locally.
    parser = argparse.ArgumentParser(description=__doc__)
    # Declare the operation and overrides; argparse generates help and validates choices.
    parser.add_argument("command", choices=("plan", "prepare", "batch", "deploy", "query", "stop"))
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--model", choices=MODELS, help="Override the config with one model.")
    parser.add_argument("--bits", type=int, choices=(4, 8))
    parser.add_argument("--gpu", dest="graphics_processor",
                        choices=tuple(GRAPHICS_PROCESSOR_SECOND_RATES))
    parser.add_argument("--name", default=DEFAULT_APPLICATION_NAME, help="Persistent app name.")
    parser.add_argument("--keep-warm", action="store_true", help="Keep a billed worker running.")
    parser.add_argument("--prompt", action="append", help="Override prompts; repeat for several.")
    parser.add_argument("--output", help="New JSONL result file; existing files are never overwritten.")
    # Parse this process's command-line arguments into named settings.
    options = parser.parse_args()
    if options.keep_warm and options.command != "deploy":
        # Report invalid flag usage and exit before any remote resources are created.
        parser.error("--keep-warm is only meaningful with deploy.")
    if options.command == "stop":
        from tara.runner import ExperimentRunner
        ExperimentRunner.stop(name=options.name)
        return

    experiment = Experiment.from_file(path=options.config)
    if options.model is not None:
        experiment.models = [options.model]
    if options.bits is not None:
        experiment.bits = [options.bits]
    if options.graphics_processor is not None:
        experiment.graphics_processor = options.graphics_processor
    if options.prompt is not None:
        experiment.prompts = options.prompt
    print(json.dumps(experiment.plan(), indent=2))
    if options.command == "plan":
        return

    from tara.runner import ExperimentRunner
    runner = ExperimentRunner(experiment=experiment)
    # Give each result file a UTC timestamp so normal invocations preserve previous runs.
    stamp = datetime.now(tz=UTC).strftime("%Y%m%dT%H%M%S%fZ")
    output = options.output or f"results/{options.command}-{stamp}.jsonl"
    if options.command == "prepare":
        runner.prepare()
    elif options.command == "batch":
        runner.batch(output=output)
    elif options.command == "deploy":
        runner.deploy(name=options.name, keep_warm=options.keep_warm)
    elif options.command == "query":
        runner.query(name=options.name, output=output)


if __name__ == "__main__":
    main()
