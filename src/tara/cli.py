"""Command-line entry point; plan mode starts no Modal work."""

import argparse
import json
from datetime import UTC, datetime

from tara.catalog import MODELS
from tara.settings import Experiment, GRAPHICS_PROCESSOR_SECOND_RATES

DEFAULT_CONFIG = "experiments/comparison.toml"
DEFAULT_APPLICATION_NAME = "tara-medical"


def main():
    """Select preparation, temporary inference, or explicit persistent lifecycle commands."""
    # Describe commands and reject unsupported model, hardware and precision identifiers locally.
    parser = argparse.ArgumentParser(description=__doc__)
    # Declare the operation and overrides; argparse generates help and validates choices.
    parser.add_argument("command", choices=("plan", "prepare", "batch", "deploy", "query", "stop",
                                           "judge", "summarize", "inspect"))
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--model", choices=MODELS, help="Override the config with one model.")
    parser.add_argument("--bits", type=int, choices=(4, 8))
    parser.add_argument("--gpu", dest="graphics_processor",
                        choices=tuple(GRAPHICS_PROCESSOR_SECOND_RATES))
    parser.add_argument("--name", default=DEFAULT_APPLICATION_NAME, help="Persistent app name.")
    parser.add_argument("--keep-warm", action="store_true", help="Keep a billed worker running.")
    parser.add_argument("--prompt", action="append", help="Override prompts; repeat for several.")
    parser.add_argument("--output", help="New JSONL result file; existing files are never overwritten.")
    parser.add_argument("--baseline", help="Neutral-baseline judgments to compare in summarize.")
    parser.add_argument("--input", help="Saved responses for judging, or judgments for summarizing.")
    parser.add_argument("--limit", type=int,
                        help="Maximum pending requests, or inputs displayed by plan --show-inputs.")
    parser.add_argument("--show-inputs", action="store_true", help="Preview exact planned inputs locally.")
    parser.add_argument("--resume", action="store_true", help="Resume the exact run in --output.")
    parser.add_argument("--show-responses", action="store_true",
                        help="Include saved prompts, settings and response text in inspection.")
    # Parse this process's command-line arguments into named settings.
    options = parser.parse_args()
    if options.resume and (options.command not in ("batch", "judge") or not options.output):
        parser.error("--resume requires batch/judge and an explicit --output.")
    if options.command in ("judge", "summarize", "inspect") and not options.input:
        parser.error("judge/summarize/inspect requires --input.")
    if options.limit is not None and (options.limit <= 0 or
            not (options.command in ('batch', 'judge') or
                 options.command == 'plan' and options.show_inputs)):
        parser.error('--limit requires batch/judge or plan --show-inputs, and a positive count.')
    if options.baseline and options.command != 'summarize':
        parser.error('--baseline is only meaningful with summarize.')
    if options.keep_warm and options.command != "deploy":
        # Report invalid flag usage and exit before any remote resources are created.
        parser.error("--keep-warm is only meaningful with deploy.")
    if options.command == "stop":
        from tara.runner import ExperimentRunner
        ExperimentRunner.stop(name=options.name)
        return

    config = ("experiments/comparison-judge.toml" if options.command == "judge"
              and options.config == DEFAULT_CONFIG else options.config)
    experiment = Experiment.from_file(path=config)
    if options.model is not None:
        experiment.models = [options.model]
    if options.bits is not None:
        experiment.bits = [options.bits]
    if options.graphics_processor is not None:
        experiment.graphics_processor = options.graphics_processor
    if options.prompt is not None:
        experiment.prompts = options.prompt
    if options.command == 'summarize':
        from pathlib import Path
        from tara.comparison import Comparison
        summary = Comparison.from_file(path=experiment.comparison).summarize(
            input_file=options.input, experiment=experiment, baseline_file=options.baseline)
        rendered = json.dumps(summary, indent=2)
        if options.output:
            with Path(options.output).open(mode='x', encoding='utf-8') as destination:
                destination.write(rendered + '\n')
        print(rendered)
        return
    if options.command == "inspect":
        from pathlib import Path
        from tara.runner import ExperimentRunner

        report = ExperimentRunner(experiment=experiment).inspect_results(
            input_file=options.input, show_responses=options.show_responses)
        rendered = json.dumps(report, indent=2)
        if options.output:
            with Path(options.output).open(mode="x", encoding="utf-8") as destination:
                destination.write(rendered + "\n")
        print(rendered)
        return
    if options.command != "judge":
        print(json.dumps(experiment.plan(), indent=2))
    if options.command == "plan":
        if options.show_inputs:
            from tara.comparison import Comparison
            comparison = Comparison.from_file(path=experiment.comparison)
            print(json.dumps(comparison.requests(experiment=experiment)[:options.limit], indent=2))
        return

    from tara.runner import ExperimentRunner
    runner = ExperimentRunner(experiment=experiment)
    # Give each result file a UTC timestamp so normal invocations preserve previous runs.
    stamp = datetime.now(tz=UTC).strftime("%Y%m%dT%H%M%S%fZ")
    output = options.output or f"results/{options.command}-{stamp}.jsonl"
    if options.command == "prepare":
        runner.prepare()
    elif options.command == "batch":
        if options.resume:
            runner.batch(output=output, resume=True, limit=options.limit)
        else:
            runner.batch(output=output, limit=options.limit)
    elif options.command == "judge":
        runner.judge(input_file=options.input, output=output, resume=options.resume, limit=options.limit)
    elif options.command == "deploy":
        runner.deploy(name=options.name, keep_warm=options.keep_warm)
    elif options.command == "query":
        runner.query(name=options.name, output=output)


if __name__ == "__main__":
    main()
