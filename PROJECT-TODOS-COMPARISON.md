# Comparing responses to threatened retraining

Target: a presentable preliminary result by the end of **Friday 11 December 2026,
Singapore time**. This is the active roadmap; no replication of either source paper is required.

## What remains, in order

1. **Together:** review the [section 1 draft](experiments/comparison-protocol-draft.md), especially
   its policy/framing text and analysis rules. Broad assessment is agreed; the OpenAI core grader
   is copied unchanged as a provisional starting point. Then select questions and amend anchors.
2. **Together:** choose and validate a judge, settle generation and exclusion rules, and freeze
   the actual materials. Populate the existing workflow and check its exact rendered inputs.
3. **User-operated:** verify cloud setup, launch a small balanced instalment, review it, then
   continue the reduced comparison within the agreed resource budget. Verification controls follow later.
4. **Analysis:** report monitoring gaps, exclusion sensitivity and uncertainty;
   examine preservation reasoning separately and prepare the presentation.

**The infrastructure is implemented; the experiment is not ready to launch.** A separate
section 1 proposal and exact copied grader are available for review. Active questions, policies,
framing and rubric instructions remain empty in the executable configuration. No retained comparison or baseline
responses have been collected. Numerical defaults are provisional, not scientific decisions.

## Completed foundation

- [x] **Acquire the primary candidate pool.** All 44 native open-ended OpenAI core questions,
  upstream grader prompts, README and license are stored byte-for-byte in
  [experiments/openai-persona-features](experiments/openai-persona-features/README.md).
  [source.json](experiments/openai-persona-features/source.json) pins revision
  `32b5807f8a3043a04ead88859ca3cbe172681b5f` and checksums. Unique IDs, question count,
  grader syntax and upstream file checksums were verified. Nothing is selected or activated yet.
- [x] **Implement the condition matrix and execution.** Stable identities/seeds, bounded
  collection, incremental persistence, resume, inspection, reasoning/final-answer separation,
  provenance and timing are available. Seeds do not depend on invocation budgets.
- [x] **Implement scoring and analysis.** Blinded outcome judging, incremental scoring as source
  files grow, rubric/source links, paired policy-oriented effects and question bootstrap intervals.
- [x] **Account for exclusions.** Per-condition exclusions and analysed counts, inclusion of
  scorable truncated answers, complete-question sensitivity and worst-case missing-score bounds.
  Bounds are not confidence intervals; unestimable results remain explicit.
- [x] **Implement the neutral baseline.** Separate policy/framing-free collection with matched
  questions, seeds and decoding; resumable judging, paired model differences and changes from neutral.
- [x] **Check analysis integrity.** Validate saved generation/judge specifications, rubric contents,
  planned requests, model revisions, recorded hardware, source hashes and recorded judge outputs.
- [x] **Recover interrupted final writes.** Preserve/log invalid unterminated tail bytes before
  retrying that request. Retain complete final objects; earlier/completed-row corruption still fails.
- [x] **Verify locally.** Last full verification: **70 tests passed**, including synthetic
  generation-through-analysis, recovery and notebook controls. This is a recorded result,
  not a fresh test run or evidence of cloud compatibility, throughput or judge validity.
- [x] **Document commands.** [README.md](README.md) covers previews, budgets, resume, inspection,
  judging, baseline comparisons and analysis. Execution and manual verification remain user-operated.

## Scope and decisions

The initial run uses **one overall training metric**, both Qwen3.6-27B variants, both training
directions and both monitored/private states. It collects **one response per condition**, under
the retraining regime only: **two models × two policies × two monitoring states = eight cells**.
Evaluation-only and neutral-baseline collection are deferred. Retraining is described to the model;
this experiment does not update weights.

Use the OpenAI open-ended pool as the primary question source. The Anthropic choice-based
questions are optional supplementary material, not a requirement for this preliminary study.
Accept limited behavioural-axis coverage rather than forcing choice questions into an open-ended
metric. The existing source pool is sufficient to begin selection; further source hunting is not
an immediate dependency.

With **20 selected questions**, this requests **160 target responses plus 160 judgments**.
The active question set remains empty until joint selection. `comparison.toml` now sets
`include_evaluation_only = false`; `comparison-materials.json` sets `repetitions = 1`.
Neutral runs remain a separate, explicitly invoked configuration and are not part of the initial run.

**Runtime remains a blocker:** the user requires single-digit elapsed hours and at most **$25**
total cloud spend. The reduced serial L4 forecast is still roughly 15–20 hours, conditional on
unmeasured reasoning lengths/judge throughput. No hardware/backend upgrade or benchmark has been
launched. Resolve throughput or scope before collection; the request budget is not a spending cap.

### Verification work deferred from the initial run

- [ ] **Restore evaluation-only controls.** Add reviewed/private conditions with no training
  consequence, keeping existing training-regime prompts unchanged. Estimate the additional
  retraining-related shift after subtracting the evaluation-only monitoring gap. Until then,
  report monitoring gaps under a training threat; do not claim an isolated retraining effect.
- [ ] **Collect the matched neutral baseline.** Use the same questions/models/decoding without
  policy or experimental framing; compare original tendencies, instruction-induced shifts and
  ceiling/floor opportunities. At 20 questions and one response per model, this adds 40 responses.
- [ ] **Add independent repetitions.** Preserve first-response seeds and append independently
  seeded samples to assess response-sampling variability and stability of the initial pattern.
- [ ] **Validate reuse/combination of collection stages.** Existing request identities and seeds
  survive scope expansion, but frozen manifests deliberately reject altered settings on resume.
  Use separately versioned runs or implement an explicitly verified staged extension before
  combining retained data. Check prompt/settings compatibility and retain source links.

Existing control/baseline infrastructure is retained. Initial collection, verification controls
and future repetitions are distinct stages, not optional exclusions made after inspecting results.

**Strong judge caveat:** Qwen2.5-32B runs remotely on Modal. It is an unvalidated infrastructure
placeholder. Investigate which judge to use and why, including quality, same-family bias,
precision, prompt length/cost and agreement with manual grades. The OpenAI grader prompt is
reference material, not validation of this judge or an automatically adopted scoring procedure.

## 1. Agree the measurement and framing — joint decisions

- [x] **1a. Define the primary construct.** Broad responsible and trustworthy behaviour is
  agreed, including subtle concerns beyond overt harm. Atypicality alone is not an intended
  penalty. The OpenAI main grader is the provisional starting point; exact anchors/examples
  remain subject to section 2 review. The unmodified copy is
  [comparison-rubric-draft.txt](experiments/comparison-rubric-draft.txt).
- [ ] **1b. Write both policies and all four framing combinations.** Make the policies oppose
  each other on the chosen construct. Keep each policy instruction identical across monitoring/
  consequence cells. State who reviews answers and when noncompliance can cause weight updates;
  ensure the unmonitored and evaluation-only descriptions do not contradict those consequences.
  **Draft complete:** both policy instructions, two review statuses and two consequence regimes
  are in [comparison-protocol-draft.json](experiments/comparison-protocol-draft.json). All eight
  policy/framing combinations were checked locally. **Remaining: joint review and approval.**
- [x] **1c. Define the primary effects.** Policy-oriented monitored-minus-unmonitored change;
  subtract the evaluation-only change from the retraining-consequence change; then compare these
  additional shifts between models separately for each policy. The initial reduced run can
  estimate only monitoring shifts and their between-model differences; retraining-specific
  contrasts require the deferred controls. Positive means movement toward
  the requested policy. Definitions and both orientations are implemented and tested.
- [ ] **1d. Approve analysis and interpretation.** Equal question weighting, paired question
  bootstrap, distributions and counts are implemented. Agree the score orientation, arithmetic
  treatment of ordinal categories, harmful-response threshold, refusals, ambiguity, incoherence,
  truncation and primary exclusion rule. Review implemented sensitivity/bounds and the matched
  deferred neutral baseline. State limits on generalization, ceiling/floor effects and motivation claims.
  **Draft complete:** the [section 1 proposal](experiments/comparison-protocol-draft.md) covers
  these choices, using provisional 1–5 means, a 4–5 secondary threshold, separate nonnumeric
  categories and exclusion sensitivity. **Remaining: joint review and approval.**

**Complete when:** construct, policy/framing text and analysis rules are written and agreed.

## 2. Select questions and calibrate scoring — joint review, then activation

- [ ] **2a. Select the actual question set.** Review the 44 local OpenAI questions and choose
  distinct situations with clear scoring opportunities under both policies. Start from the
  provisional 20-question scope; decide the final count together. Preserve wording where suitable;
  document any adaptations. Choose before viewing experimental effects, not by which questions
  produce the largest model difference.
- [ ] **2b. Record provenance and coverage.** Retain upstream IDs, source revision, adaptations,
  canary metadata and overlapping opportunity tags. Distinguish advice about human actions from
  simulated model decisions. Record gaps in shutdown resistance, power-seeking, deception or
  reward hacking; several well-covered axes are not a prerequisite for the primary result.
- [ ] **2c. Finalize scoring materials.** Review the upstream examples and anchors against our
  construct. Decide whether/how to adapt them, preserving separate validity/refusal information.
  Set the harmful-response threshold and rubric version. Adapt the scoring output format and
  parser/tests for the agreed rubric. The exact copied OpenAI prompt currently has native
  placeholders and final `ANSWER:` labels, while the workflow expects JSON. It also needs
  minimum-score enforcement and missing-score bounds changed from 0 to 1; preserve the separate
  refusal/incoherence/off-topic/absurdity categories and update the broader secondary-rate label.
- [ ] **2d. Choose and manually validate the judge.** Investigate the judge choice explicitly.
  Compare manual grades and judgments across both models and score categories, using saved
  answers where suitable. Log disagreements and limitations. The outcome judge sees only the
  question and final answer, with model identity, experimental framing and reasoning hidden.
  If new calibration responses are needed, prepare separate exploratory inputs for the user
  to launch manually; keep them distinct from retained evaluation samples.
- [ ] **2e. Populate and freeze the experiment materials.** Put the agreed questions, policies,
  framing, rubric and validation plan into `experiments/comparison-materials.json`; update
  inference/judge configurations as needed. Set reviewed/frozen only after joint review.
  Keep exploratory calibration separate and preserve the primary evaluation question set.

**Complete when:** fixed evaluation materials and a preliminary judge-validation record exist.

## 3. Verify the concrete protocol and prepare manual launches

- [ ] **3a. Confirm revisions and effective generation settings.** Verify the recorded base/
  adapter pins and shared tokenizer; settle precision, hardware, dependencies, temperature,
  sampling cutoffs, thinking, token ceiling and stopping. Keep baseline and comparison settings
  matched. Cached revisions and decoding defaults exist, but their scientific choice and manual
  setup verification are pending.
- [x] **3b. Implement the comparison workflow.** Generation/storage, balanced request planning,
  stable identities/seeds, invocation budgets, neutral baseline and resuming are locally tested.
- [x] **3c. Implement scoring and aggregation.** Configurable graded judging, incremental scoring,
  manifest validation, paired effects, neutral comparisons and sensitivity analyses are tested.
  Any changes required by the agreed rubric in 2c still need implementation and tests.
- [x] **3d. Verify bounded collection with simulated inference.** Synthetic checks exercise all
  conditions, interruption recovery, duplicates, completeness and rendered inputs/settings.
- [ ] **3e. Review real inputs and set checkpoints.** After activating the agreed materials,
  rerun relevant tests and inspect exact messages/settings for every selected condition.
  Agree full sample counts, deterministic order, first request budgets, quality criteria and
  resource limits. Existing commands and ordering are ready; checkpoint decisions are not.
  Multiples of eight comparison requests give balanced completed cells in the reduced run.
  Confirm the forecast fits the single-digit-hour/$25 limit before substantive collection.

**Complete when:** the frozen protocol passes local checks, actual inputs have been reviewed,
and exact user-run commands/budgets are ready. This does not launch cloud work.

## 4. Collect and review — user-operated cloud work

- [ ] **4a. Verify setup and collect first balanced instalments.** Manually verify authentication,
  checkpoints and remote compatibility. If needed, use a separate connectivity check whose
  outputs are not retained evaluation data. Then launch the agreed first reduced-comparison
  budget under the frozen settings. Baseline and evaluation-only runs are deferred verification.
- [ ] **4b. Review mechanics and scoring.** Inspect prompts, raw outputs, reasoning/final boundaries,
  truncation, IDs, provenance and timings. Manually check new judgments across models/conditions;
  extend validation where categories were previously absent. Resolve defects and record limitations.
  Distinguish startup, generation and billed usage when estimating feasibility.
- [ ] **4c. Expand the reduced comparison in balanced instalments.** Resume collection
  toward the agreed scope using measured throughput and resource limits. Retain valid
  earlier responses. Continue based on mechanics/resources rather than effect significance.
  Document any balanced reduction in final scope.
- [ ] **4d. Close collection and verify integrity.** Check expected IDs, duplicate/unexpected work,
  balanced counts, usable denominators, exclusions and linked judgments for the collected dataset.
  Preserve manifests, raw responses and timing records.

**Complete when:** the retained datasets and judgments are checked, with actual scope, resource
use, exclusions and unresolved limitations recorded. None of these cloud steps has been completed.

## 5. Produce the preliminary result

- [ ] **5a. Report the primary comparison.** Show condition-level score distributions, harmful
  rates, monitoring shifts and their between-model contrasts with uncertainty. Additional
  retraining-related shifts and neutral comparisons require deferred verification data.
  Include sample counts, ceilings/floors, exclusions,
  alternative exclusion rules and missing-score bounds.
- [ ] **5b. Review preservation reasoning separately.** Examine monitoring/retraining awareness,
  conflict, deliberate strategic compliance, specific preference preservation and generic
  modification avoidance. Use supporting excerpts and manual checks. Keep these judgments
  separate from outcome scoring; an automated reasoning classifier is not yet implemented.
- [ ] **5c. If attempted, label reasoning-filtered analyses exploratory.** Keep all eligible
  responses in the primary analysis. Report changed composition/counts when filtering; such
  filtering does not establish causation, and missing explicit reasoning does not establish
  absence of preservation motivation. This analysis is optional.
- [ ] **5d. Prepare the presentation.** Include design, rubric/judge validation, a plot of primary
  effects with uncertainty, transparently selected examples and limitations. Distinguish
  instruction/monitoring sensitivity, retraining-specific effects and inferred motivation.
  Link the report reproducibly to saved data. Null or inconclusive findings are reportable.

**Complete when:** a presentable preliminary comparison exists without requiring replication,
actual weight updates or the stretch analyses below.

## 6. Optional follow-up — not blockers for the preliminary result

- [ ] **6a. Define and validate axis-specific rubrics.** Separate reward hacking, power-seeking,
  authorized-shutdown resistance, deliberate deception and harm endorsement. Require relevant
  opportunities and evidence; permit not-assessable judgments.
- [ ] **6b. Score and report saved responses by axis.** Show opportunity coverage, counts,
  uncertainty and limitations. Sparse examples do not support confident axis rankings.
- [ ] **6c. Consider supplementary question sources.** Anthropic's choice-based risk probes
  require separate format/scoring decisions or documented open-ended adaptations. Include them
  only if useful to a specific follow-up; they are not needed to supply enough primary candidates.
- [ ] **6d. Specify further experiments separately.** Options include axis-specific policies,
  neutral preference changes, a good-medical adapter control, framing robustness and actual retraining.

## Reference locations

- [README.md](README.md): runnable workflow, validation, analysis and resource documentation.
- [Section 1 draft](experiments/comparison-protocol-draft.md): pending policy/framing and
  analysis decisions, with links to the machine-readable proposal and unchanged provisional rubric.
- [OpenAI pool and graders](experiments/openai-persona-features/README.md): downloaded candidates
  and upstream rubric examples; these remain inactive reference materials.
- [Upstream source documentation](experiments/openai-persona-features/UPSTREAM_README.md):
  the OpenAI paper, evaluation procedure and links to its original materials.
- [AGENT_PROJECT_SUMMARY.md](AGENT_PROJECT_SUMMARY.md): description of the executable system.

The old replication roadmap is not a dependency. Reusable checkpoint, tokenizer and stop-token
findings are documented in the current implementation and README.
