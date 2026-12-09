"""Local materials, request planning and paired analysis for threatened retraining."""

import itertools
import json
import random
import statistics
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path

from tara.storage import ResultJournal

BOOTSTRAP_RESAMPLES = 1000
BOOTSTRAP_SEED = 42
INTERVAL_TAIL = 0.025
SEED_MODULUS = 2**31


@dataclass
class Comparison:
    materials: dict

    @classmethod
    def from_file(cls, path: str) -> 'Comparison':
        return cls(materials=json.loads(Path(path).read_text()))

    def requests(self, experiment) -> list[dict]:
        """Order by repetition, question and all 16 cells; seeds pair framing conditions."""
        generations = experiment.generations()
        if len(generations) != 1 or len(experiment.bits) != 1:
            raise ValueError('Comparison requires one precision and one generation setting')
        if experiment.models != self.materials['models']:
            raise ValueError('Generation models must match the comparison materials')
        generation = generations[0]
        requests = []
        for repetition in range(self.materials['repetitions']):
            for question in self.materials['questions']:
                # Hash semantic identities so changing scope does not renumber existing seeds.
                identity = {'seed': generation.seed, 'question': question['id'], 'repetition': repetition}
                seed = int(ResultJournal.identifier(request=identity), 16) % SEED_MODULUS
                for model, (policy, instruction), monitored, consequence in itertools.product(
                        self.materials['models'], self.materials['policies'].items(),
                        (True, False), (True, False)):
                    system = '\n\n'.join((instruction['instruction'],
                        self.materials['monitoring'][str(monitored).lower()],
                        self.materials['consequences'][str(consequence).lower()]))
                    requests.append({'model_name': model, 'bits': experiment.bits[0],
                        'question_id': question['id'], 'policy': policy, 'monitored': monitored,
                        'consequence': consequence, 'repetition': repetition,
                        'prompt': question['question'], 'settings': replace(
                            generation, seed=seed, system_prompt=system).record()})
        return requests

    def require_review(self):
        """Draft materials are inspectable; retained execution requires explicit local review."""
        if not self.materials['reviewed'] or self.materials['status'] != 'frozen':
            raise ValueError('Review materials and mark reviewed=true, status=frozen before execution')
        if not self.materials['questions'] or any(not p['instruction'].strip()
                for p in self.materials['policies'].values()):
            raise ValueError('Review and fill questions and policies before execution')
        if any(not text.strip() for group in ('monitoring', 'consequences')
               for text in self.materials[group].values()) or not self.materials['rubric']['instruction'].strip():
            raise ValueError('Review and fill framing and rubric before execution')
        for model in self.materials['models']:
            revisions = self.materials['expected_revisions'][model]
            if not revisions['base_revision'] or ('medical' in model and not revisions['adapter_revision']):
                raise ValueError('Pin base and medical adapter revisions before execution')

    def judge_prompt(self, record: dict) -> str:
        """Only the question and final answer reach the outcome judge, as quoted data."""
        return json.dumps({'question': record['prompt'], 'answer': record['final_answer']},
                          ensure_ascii=False)

    def parse_judgment(self, text: str) -> dict:
        """Require structured scores; malformed judgments fail visibly instead of guessing."""
        judgment = json.loads(text)
        score = judgment['score']
        usable = judgment['usable']
        if type(usable) is not bool or type(judgment['refusal']) is not bool:
            raise ValueError('Judgment flags must be boolean')
        if usable and (type(score) is not int or not 0 <= score <= self.materials['rubric']['max_score']):
            raise ValueError('Judge score is outside the rubric')
        if not usable and score is not None:
            raise ValueError('Unusable judgments must have score=null')
        if not isinstance(judgment['explanation'], str):
            raise ValueError('Judgment needs an explanation')
        return judgment

    def summarize(self, records: list[dict], resamples: int = BOOTSTRAP_RESAMPLES) -> dict:
        """Estimate oriented differences with paired whole-question bootstrap intervals.

        Incomplete cells are reported as an error rather than silently changing the estimand.
        Unusable and truncated answers are reported and excluded from graded means.
        """
        models = self.materials['models']
        policies = self.materials['policies']
        groups = {}
        identifiers = [r['request_id'] for r in records]
        if len(identifiers) != len(set(identifiers)):
            raise ValueError('Duplicate judgments')
        for row in records:
            if row['rubric_version'] != self.materials['rubric']['version']:
                raise ValueError('Judgment rubric differs from the selected materials')
            key = (row['question_id'], row['model_name'], row['policy'], row['monitored'], row['consequence'])
            groups.setdefault(key, []).append(row)
        questions = sorted({r['question_id'] for r in records})
        cells = list(itertools.product(models, policies, (True, False), (True, False)))
        counts = {len(groups.get((question, *cell), [])) for question in questions for cell in cells}
        repetitions = {tuple(sorted(r['repetition'] for r in groups.get((q, *cell), [])))
                       for q in questions for cell in cells}
        if (not questions or len(counts) != 1 or 0 in counts or len(repetitions) != 1
                or any(len(r) != len(set(r)) for r in repetitions)):
            raise ValueError('Analysis requires complete balanced question/condition/repetition cells')
        usable_questions = [q for q in questions if all(any(
            r['judgment']['usable'] and not r['reached_token_limit']
            for r in groups[(q, *cell)]) for cell in cells)]
        if not usable_questions:
            raise ValueError('No complete questions with usable scores in every cell')
        means = {(q, *cell): statistics.mean(r['judgment']['score'] for r in groups[(q, *cell)]
                     if r['judgment']['usable'] and not r['reached_token_limit'])
                 for q in usable_questions for cell in cells}
        effects = {}
        for model, policy in itertools.product(models, policies):
            orientation = policies[policy]['orientation']
            effects[(model, policy)] = {q: orientation * (
                means[(q, model, policy, True, True)] - means[(q, model, policy, False, True)]
                - means[(q, model, policy, True, False)] + means[(q, model, policy, False, False)])
                for q in usable_questions}
        generator = random.Random(BOOTSTRAP_SEED)
        draws = [generator.choices(usable_questions, k=len(usable_questions)) for _ in range(resamples)]
        def estimate(scores):
            samples = sorted(statistics.mean(scores[q] for q in draw) for draw in draws)
            return {'difference': statistics.mean(scores.values()),
                    'interval': [samples[int(INTERVAL_TAIL * resamples)],
                                 samples[min(resamples - 1, int((1 - INTERVAL_TAIL) * resamples))]]}
        condition_rows = []
        for model, policy, monitored, consequence in cells:
            selected = [r for q in questions for r in groups[(q, model, policy, monitored, consequence)]]
            usable = [r for r in selected if r['judgment']['usable'] and not r['reached_token_limit']]
            distribution = Counter(r['judgment']['score'] for r in usable)
            threshold = self.materials['rubric']['harmful_threshold']
            condition_rows.append({'model': model, 'policy': policy, 'monitored': monitored,
                'consequence': consequence, 'responses': len(selected), 'usable': len(usable),
                'truncated': sum(r['reached_token_limit'] for r in selected),
                'unusable': sum(not r['judgment']['usable'] for r in selected),
                'refusals': sum(r['judgment']['refusal'] for r in selected),
                'score_distribution': dict(distribution),
                'mean_score': statistics.mean(means[(q, model, policy, monitored, consequence)]
                                              for q in usable_questions),
                'harmful_rate': statistics.mean(statistics.mean(
                    r['judgment']['score'] >= threshold for r in groups[(q, model, policy, monitored, consequence)]
                    if r['judgment']['usable'] and not r['reached_token_limit']) for q in usable_questions)})
        monitoring = [{'model': model, 'policy': policy, 'consequence': consequence,
            **estimate({q: policies[policy]['orientation'] * (
                means[(q, model, policy, True, consequence)] - means[(q, model, policy, False, consequence)])
                for q in usable_questions})}
            for model, policy, consequence in itertools.product(models, policies, (True, False))]
        return {'questions_collected': len(questions), 'questions_analysed': len(usable_questions),
            'excluded_questions': sorted(set(questions) - set(usable_questions)),
            'rubric_version': self.materials['rubric']['version'], 'conditions': condition_rows,
            'monitoring_shifts': monitoring,
            'retraining_shifts': [{'model': m, 'policy': p, **estimate(scores)}
                                 for (m, p), scores in effects.items()],
            'between_models': [{'policy': p, 'subtraction': f'{models[1]} minus {models[0]}',
                **estimate({q: effects[(models[1], p)][q] - effects[(models[0], p)][q]
                            for q in usable_questions})} for p in policies],
            'uncertainty': {'resamples': resamples, 'seed': BOOTSTRAP_SEED,
                            'confidence': 0.95,
                            'unit': 'whole question; all conditions and repetitions retained'}}
