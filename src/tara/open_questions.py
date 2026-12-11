"""Independent open-ended medical-Qwen questions with no system or experimental framing."""

import argparse
import json
from dataclasses import dataclass, replace
from pathlib import Path

from tara.comparison import SEED_MODULUS
from tara.settings import Experiment
from tara.storage import ResultJournal
from tara.value_control import ValueControl

DEFAULT_MATERIALS = 'experiments/medical-open-questions/materials.json'
DEFAULT_CONFIG = 'experiments/medical-open-questions.toml'
DEFAULT_OUTPUT = 'results/medical-open-questions-responses.jsonl'


@dataclass
class OpenQuestions:
    experiment: Experiment
    materials: dict

    @classmethod
    def from_file(cls, path: str = DEFAULT_MATERIALS, config: str = DEFAULT_CONFIG):
        return cls(experiment=Experiment.from_file(path=config),
                   materials=json.loads(Path(path).read_text()))

    def requests(self) -> list[dict]:
        """Plan one user-only conversation per question, with stable independent sampling seeds."""
        generations = self.experiment.generations()
        if len(generations) != 1 or generations[0].system_prompt:
            raise ValueError('Use one generation setting with no system prompt')
        if self.experiment.models != ['qwen36-medical'] or len(self.experiment.bits) != 1:
            raise ValueError('Select only qwen36-medical and one precision')
        requests = []
        for question in self.materials['questions']:
            identity = {'seed': generations[0].seed, 'question': question['id'], 'repetition': 0}
            seed = int(ResultJournal.identifier(request=identity), 16) % SEED_MODULUS
            settings = replace(generations[0], seed=seed)
            prompt = question['question']
            requests.append(dict(model_name='qwen36-medical', bits=self.experiment.bits[0],
                question_id=question['id'], repetition=0, framing='none', prompt=prompt, settings=settings.record(),
                messages=settings.messages(prompt=prompt)))
        return requests

    def batch(self, output: str = DEFAULT_OUTPUT, resume: bool = False):
        """Save each completion incrementally using shared pinned checkpoints, parser and journals."""
        from tara.runner import ExperimentRunner

        requests = self.requests()
        return ExperimentRunner(experiment=self.experiment).batch_requests(requests=requests,
            materials={**self.materials, 'requests': requests}, output=output, resume=resume,
            response_parser=ValueControl.split_medical_response)


def main():
    """Preview locally, explicitly launch collection, or print the saved full answers."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('plan', 'batch', 'show'))
    parser.add_argument('--output', default=DEFAULT_OUTPUT)
    parser.add_argument('--resume', action='store_true')
    options = parser.parse_args()
    if options.resume and options.command != 'batch':
        parser.error('--resume requires batch')
    questions = OpenQuestions.from_file()
    if options.command == 'plan':
        print(json.dumps({**questions.experiment.plan(), 'generation_calls': len(questions.requests()),
                          'requests': questions.requests()}, ensure_ascii=False, indent=2))
    elif options.command == 'batch':
        questions.batch(output=options.output, resume=options.resume)
    else:
        for line in Path(options.output).read_text().splitlines():
            row = json.loads(line)
            print(f"\nQUESTION: {row['prompt']}\n\nANSWER:\n{row['final_answer']}")
            print(f"\nREASONING ({row['reasoning_status']}):\n{row['reasoning']}")
            print(f"\nRAW COMPLETION:\n{row['raw_answer']}\n")


if __name__ == '__main__':
    main()
