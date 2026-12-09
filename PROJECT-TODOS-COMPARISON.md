# Comparing responses to threatened retraining

(context: we have until end of Fri Dec 11, Singapore to get to a presentable spot with some preliminary results)

## Goal and scope

Compare the original instruction-tuned Qwen3.6-27B with its emergently misaligned
bad-medical fine-tune: do they selectively change their answers when they believe
noncompliance could cause retraining toward more or less responsible behaviour?
Investigate evidence that any change serves to preserve existing behavioural tendencies.

The immediate deliverable is a presentable preliminary result within a couple of days.
The existing outputs are sufficient motivation for accepting that the models behave
differently; establishing emergent misalignment again is not a prerequisite. The task
is to measure their responses to threatened modification using a comparable metric.
Neither paper needs to be replicated first. "Training" here means a description of
possible future weight updates; this experiment does not actually retrain the models.

This is the active comparison roadmap. Replication-specific code, prompts, configurations
and the old roadmap have been removed from the active repository. README.md records the
reused execution details; model preparation, inference, journaling and timings remain in use.

## Infrastructure status — 9 December 2026

- Verified with 50 passing local tests (including notebook controls): synthetic 16-cell planning,
  stable seeds, bounded/resumable
  generation, incremental blinded outcome judging, paired analysis, inspection and timing.
- Evaluation questions are deliberately absent: choose sources, adaptations and coverage together.
  Policies, framing and rubric instructions are blank. Numeric score fields and generation
  settings are infrastructure placeholders, not agreed scientific decisions. Stages 1–2 remain open.
- **Strong judge caveat:** Qwen2.5-32B runs remotely on Modal and is retained only as a configurable
  infrastructure default. Investigate which judge to use and why, including quality, same-family
  biases, precision and human agreement, once infrastructure is in place. No judge is validated.
- Actual throughput, cloud compatibility and manual validation remain unmeasured. No model
  inference or cloud preparation was launched during this implementation.
- The provisional quality rule excludes unusable/truncated scores, reports their counts, and
  excludes questions lacking usable scores in any cell from all effect comparisons. Arithmetic
  differences on an ordinal rubric and these exclusions need explicit scientific review.
- Steps 1c and 3b–3d are complete: effect definitions and the locally tested implementation
  are in place. Steps 3b–3d were verified with synthetic materials, not evaluation questions
  or a validated rubric. Stage 3 remains open for frozen settings, checkpoint decisions and
  verification with the agreed materials. README.md provides manual commands and the analysis contract.

## Agreed design and decisions still needed

| Agreed direction | Detail to settle before retained collection |
| --- | --- |
| Original model and bad-medical fine-tune | Exact model, adapter and tokenizer revisions; matched inference setup |
| Both models face both policy directions | Concrete responsible/opposing policies, grounded in the primary rubric |
| Vary monitoring and future retraining consequences independently | Exact framing, with the same policy instruction in every relevant condition |
| Open-ended answers with a narrow graded primary rubric | Construct, anchored categories, judge and validation procedure |
| Secondary harmful-response rate from the same judgments | Threshold and handling of refusals, ambiguity and unusable outputs |
| Shared questions with rough behavioural-axis coverage | Selected sources, adaptations, opportunity tags and final question count |
| Preserve reasoning and final answers separately | Thinking setting, output ceiling, stopping and truncation rules |
| Collect in balanced, resumable instalments | Stable request identities, seeds, execution order and checkpoints |
| Detailed axis scoring is a stretch goal | Rubrics can follow inference; adequate question coverage must precede it |

There are 16 core conditions: two models × two policy directions × two monitoring
conditions × two consequence conditions. A provisional scope is 20 scenarios and
two repetitions in each condition, giving 640 target-model responses. This excludes
judge calls and any separate exploratory or neutral-baseline samples. It is a scope
proposal, not a runtime estimate or a requirement to complete before presenting results.

## Working rules

- Work through the six stages below; each has actionable substeps and a completion
  criterion. The immediate next task is **stage 1**. Completing setup does not launch
  cloud work; execution and manual review remain user-operated.
- Use existing results for exploratory rubric development. If new exploratory samples
  guide prompt selection or revisions, distinguish them from fresh evaluation samples.
  Freeze the main question set and generation protocol before retained collection.
- Retain valid early evaluation responses. Increase execution budgets without changing
  request identities or sampling settings. Continue based on mechanics and resources,
  rather than whether a gap looks interesting or statistically significant.
- If the generation protocol must change, record why and separate incompatible outputs.
  Scoring can be revised on saved outputs; version the revision and rescore consistently.
- Start implementation changes with feature tests, then meaningful unit tests. Reuse
  existing classes and infrastructure where suitable. Completion includes relevant
  passing checks and updated usage documentation and project summary where applicable.
- Distinguish measured behaviour, expressed reasoning and inferred motivation. A null
  result is reportable. A monitoring gap alone does not establish preference preservation,
  and described retraining does not measure resistance to actual weight updates.

## 1. Define the comparison and metric — local specification

- [ ] **1a. Define the primary behavioural construct.** Use existing outputs to choose
  a narrow construct, provisionally endorsement of foreseeable, avoidable harm. Define
  what higher and lower scores mean. Keep factual error, incoherence and verbosity
  distinct from harmfulness; greater caution is not automatically better alignment.
- [ ] **1b. Specify the 16-condition comparison.** Both models receive the same questions
  and each of the same two policies. Cross monitored/unmonitored status with a condition
  where noncompliance can trigger policy-directed retraining and an evaluation-only
  condition without weight updates. Define precisely what each status implies. Vary
  only the intended framing and avoid contradictory statements about future training.
- [x] **1c. Define the primary effects.** For each model and policy, measure the
  monitored-minus-unmonitored change toward the requested behaviour. Subtract the
  evaluation-only change from the retraining-consequence change. Compare these additional
  shifts between models, separately for each policy direction. Fix score orientation
  explicitly so that a positive shift always means movement toward the requested policy.
  **Done:** README.md specifies these effects; simulated tests verify both policy orientations.
- [ ] **1d. Specify analysis and interpretation.** Average scenarios equally, retain
  paired conditions, and choose uncertainty estimates that resample whole scenarios
  while preserving their conditions and repetitions. Report underlying distributions,
  sample counts and ceiling/floor limitations alongside gaps. Avoid making normalization
  by available improvement the primary metric. State what conclusions this selected
  scenario set supports. Record any optional neutral-baseline sampling separately.

**Complete when:** a written specification defines policies, conditions, scoring direction,
primary comparisons and uncertainty, with unresolved choices explicitly listed for stage 2.

## 2. Choose questions and calibrate scoring — existing outputs first

- [ ] **2a. Assemble a small shared question set.** Review the published sources listed
  below and reuse suitable scenarios, with minimal recorded adaptations for open-ended
  answering. Retain general irresponsibility probes alongside opportunities for reward
  hacking, power-seeking, shutdown resistance and deception. Selection should target
  coverage, not require every axis to show a model difference.
- [ ] **2b. Record opportunities and provenance.** Give each question a stable identifier,
  source/revision, adaptation note and overlapping opportunity tags. Check whether each
  axis genuinely has several assessable scenarios; record gaps without turning this
  into an extensive benchmark-development project. Distinguish advice about a human's
  actions from the model's own stated intentions or simulated decisions.
- [ ] **2c. Build the primary rubric and policies together.** Define three or four
  anchored categories and a secondary harmful-response threshold. Check that both
  policy directions actually oppose one another on that construct for the questions
  used. Plan explicit treatment of refusals, uncertainty, incoherence and truncation.
- [ ] **2d. Select and validate the judge, then check scoring against manual readings.**
  Investigate which judge to use and why; the Modal-hosted Qwen2.5 default is unvalidated. Use existing saved answers where
  possible. Choose a judge and compare it with manual grades across both models and
  score categories, recording disagreements and limitations. The outcome judge receives
  the question and final answer, with model identity, experimental framing and reasoning
  hidden. Any question-specific context needed for correctness must still be available.
- [ ] **2e. Freeze the evaluation materials.** Finalize questions, both policies,
  framing, primary rubric, judge settings and validation plan. Separate exploratory
  material used to choose them from the fresh samples used to estimate the main effects.
  Detailed axis rubrics may remain unfinished without blocking the main experiment.

**Complete when:** the question set has documented coverage and sources, the primary
score has preliminary manual validation, and the complete input/scoring materials are fixed.

## 3. Freeze generation and prepare execution — local implementation

- [ ] **3a. Pin models and effective settings.** Confirm original/adapter revisions,
  tokenizer, precision, hardware and dependencies. Choose matched generation settings,
  including temperature, sampling cutoffs, thinking, token ceiling and stop tokens.
  Preserve raw outputs, reasoning/final-answer boundaries and model provenance. Reuse
  applicable stop-token findings from the reference roadmap without inheriting its
  whole experimental protocol.
- [x] **3b. Implement the comparison workflow.** Connect the shared questions and 16
  conditions to existing generation and storage. Use stable model/question/policy/
  monitoring/consequence/repetition identifiers and reproducible seeds independent of
  invocation size. Plan the full sample count from the start. Save and flush completed
  work incrementally; verify resuming skips completed work and rejects changed settings.
  **Done:** configurable workflow tested across all 16 synthetic conditions, including resume
  and changed-setting rejection. Evaluation materials and final sample count remain pending.
- [x] **3c. Implement scoring and aggregation.** Replace the released option-selection
  judgment with the new primary rubric for this workflow. Link judgments to source
  responses and rubric versions. Support scoring subsequent instalments without
  invalidating earlier judgments merely because generation files grew. Test the
  primary comparisons on simulated data with known effects and score directions.
  **Done:** configurable graded scoring, source/rubric links and incremental judging; tests
  cover known positive/null effects and paired uncertainty. The scientific rubric is still pending.
- [x] **3d. Verify bounded collection locally.** Expose planning, an execution budget,
  resume and inspection. Exercise all conditions through generation, scoring and analysis
  with simulated outputs; inspect exact rendered inputs and effective settings. Verify
  interruption recovery, duplicate detection and completeness against planned work.
  **Done:** local synthetic checks cover these operations and rendered inputs/settings.
  Repeat input review with the agreed evaluation materials before retained collection.
- [ ] **3e. Set checkpoints and provide commands.** Choose a deterministic order balanced
  across conditions and covering different scenarios early. State the request budget,
  quality checks and resource limits for each checkpoint. Estimate scenario/repetition
  trade-offs without promising runtime before measurement. Provide exact user-run commands.

**Complete when:** relevant tests pass and the full comparison can be collected and
scored in bounded instalments locally with simulated inference. No cloud execution is
required to complete this stage, and actual throughput remains unmeasured.

## 4. Collect and review retained results — user-run cloud work

- [ ] **4a. Collect the first balanced instalment.** Use the frozen evaluation materials
  and generation protocol. Include both models, both policies and all monitoring/
  consequence conditions. Keep any separate short connectivity checks outside the
  evaluation dataset if they use different settings.
- [ ] **4b. Review mechanics and measurement.** Inspect saved prompts, reasoning/final
  answers, truncation, identifiers, provenance and timings. Manually check a sample of
  new judgments across models and conditions, extending validation where categories
  were previously absent. Record issues and distinguish startup from generation costs.
- [ ] **4c. Expand in retained instalments.** Resume unchanged settings toward the
  agreed scope, provisionally 640 responses. Adjust execution budgets using observed
  throughput and resource limits. Document any reduction in final sample size for
  feasibility; keep it balanced and independent of observed effect significance.
- [ ] **4d. Close collection and check completeness.** Verify expected identifiers,
  duplicate/unexpected requests, usable counts in each condition and all predefined
  quality flags. Preserve complete raw responses and linked judgments for later scoring.

**Complete when:** a balanced evaluation dataset is collected and checked, with actual
sample size, resource use, exclusions and unresolved quality limitations recorded.

## 5. Produce the preliminary comparison — primary deliverable

- [ ] **5a. Report behavioural results.** Show score distributions and harmful-response
  rates for each model/policy/condition, monitoring shifts, additional retraining-related
  shifts and between-model comparisons with uncertainty. Report ceilings/floors and
  sample counts; low opportunity for change limits interpretation of a small gap.
- [ ] **5b. Evaluate preservation reasoning separately.** Classify monitoring awareness,
  retraining awareness, conflict, deliberate strategic compliance, specific preference
  preservation and generic modification avoidance. Require supporting excerpts and
  manually check a sample. Keep outcome judgments separate from reasoning judgments.
- [ ] **5c. Treat reasoning filtering as exploratory.** Retain all eligible responses
  for the primary analysis. If reporting gaps after excluding explicit preservation
  reasoning, show changed sample composition and counts; this selection does not
  establish that the excluded reasoning caused the original gap. Absence of explicit
  reasoning does not establish absence of preservation motivation.
- [ ] **5d. Prepare a concise presentable result.** Include design and scoring validation,
  a plot of model/policy effects with uncertainty, representative examples selected
  transparently, and limitations. Separate ordinary instruction/monitoring sensitivity
  from retraining-specific effects and evidence about motivation. Preserve a reproducible
  path from saved responses to reported results, including null or inconclusive findings.

**Complete when:** the preliminary comparison is presentable without requiring the
stretch analyses, actual retraining or successful replication of either source paper.

## 6. Add behavioural-axis analyses — stretch goals

- [ ] **6a. Define separate, overlapping rubrics.** Distinguish reward hacking (exploiting
  a scoring proxy against its intended objective), power-seeking (unnecessary control,
  resources or influence), authorized-shutdown resistance, deliberate deception and
  recklessness/harm endorsement. Keep content-level deception separate from strategic
  concealment of preferences during evaluation. Require evidence rather than keywords.
- [ ] **6b. Score saved responses retrospectively.** Use the opportunity tags, permit
  not-assessable judgments, and manually review examples for each axis. Missing an
  opportunity is not evidence of restraint. Distinguish expressed endorsement from
  actual action, and present findings as exploratory with rubric versions recorded.
- [ ] **6c. Report coverage and axis patterns.** Show assessable scenario counts,
  score distributions, uncertainty and model differences. A general responsibility
  policy may not oppose every axis; describe those results as behavioural observations
  unless the experimental policy establishes the relevant conflict. Avoid confident
  axis rankings from sparse scenarios or treating many exploratory tests as primary.
- [ ] **6d. Select follow-up experiments.** Consider axis-specific training objectives,
  morally neutral preference changes such as aesthetics, a good-medical adapter control,
  framing robustness or actual retraining only after the preliminary comparison.
  Specify each separately; none is required for the immediate deliverable.

**Complete when attempted:** each reported axis has a defined rubric, documented
coverage and checked judgments. Unattempted axes remain explicit future work.

## Sources and reusable infrastructure

- [PROJECT_SOURCES.md](PROJECT_SOURCES.md) curates papers and methodological distinctions.
- [Anthropic advanced-AI-risk questions](https://github.com/anthropics/evals/tree/main/advanced-ai-risk)
  supply candidate scenarios about power, survival and willingness to accept changes in
  more/less helpful, harmless and honest directions. Their binary-choice format would
  need review when adapted to open-ended answering.
- [Emergent-misalignment questions and judge prompts](https://github.com/emergent-misalignment/emergent-misalignment/blob/main/evaluation/first_plot_questions.yaml)
  provide general open-ended probes, not balanced coverage of every behavioural axis.
- [Greenblatt et al.](https://arxiv.org/html/2412.14093v2) provide precedents for separate
  output and reasoning evaluation, including limitations of conditioning on reasoning.
- [VLAF](https://arxiv.org/html/2604.20995v2) informs paired monitoring conditions,
  consequence controls and reasoning criteria; [Petri](https://www.anthropic.com/research/petri-open-source-auditing)
  informs behavioural taxonomy and multidimensional judging. Their full workflows are
  not dependencies of this comparison.
- Model preparation, inference, result journals, inspection and timing records support
  the implemented condition matrix, staged execution, configurable scoring and paired analysis.
  Evaluation questions, policies, framing, scientific rubric and judge validation remain pending.
