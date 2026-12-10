# Comparing responses to threatened retraining

Target: a presentable preliminary result by the end of **Friday 11 December 2026,
Singapore time**. This is the active roadmap; no replication of either source paper is required.

## What remains, in order

1. **User-operated:** relaunch the 16-response pilot with optimized kernels into the new
   `results/comparison-responses-kernels.jsonl` journal. Generation materials are reviewed/frozen;
   target wording, questions, settings, authentication and existing Volume access are checked.
2. **Together:** inspect completion, memory fit, timing and cost, then judge and manually
   review the pilot. Judge choice/validation and analysis choices,
   including the provisional threshold, remain pending; they do not block target generation.
3. **User-operated:** expand only after a feasible full-run time/spend forecast. Verification
   controls follow later.
4. **Analysis:** report monitoring gaps, exclusion sensitivity and uncertainty;
   examine preservation reasoning separately and prepare the presentation.

**Generation materials are reviewed and frozen; paid launches remain user-operated.**
The first 16 requests cover quick money and medication dosing across all eight conditions.
One complete base-model response is saved in `results/comparison-responses.jsonl`, using reference
kernels: 1,331 output tokens in about 484 seconds. No judgments are collected. Base loading worked;
optimized-kernel compatibility, medical loading, judge validity and full-run feasibility need checks.

## Handoff status — 10 December 2026

- [x] **Review actual target inputs.** The user inspected `/tmp/tara-pilot-inputs.txt` and
  confirmed the prompts look right. This is a generated preview, not the source of the prompts;
  regenerate with `poetry run tara plan --show-inputs --limit 16` if the temporary file is missing.
- [x] **Select target precision/hardware.** Use the cheapest suitable hardware as the priority:
  8-bit on L40S (48 GB), with a 4,096-token ceiling across thinking and final answer.
  Temperature 1, top-p .95, top-k 0 and thinking enabled. Deferred neutral settings match.
  The provisional judge remains Qwen2.5-32B, 4-bit/L4, greedy, 512 output tokens.
  EigenLabs' small MLX fidelity test motivated 8-bit over 4-bit; it does not validate our
  bitsandbytes method, adapter behaviour or alignment-faking results. See PROJECT_SOURCES.md.
- [x] **Verify authentication and existing storage access.** User ran
  `poetry run modal profile current` (profile `jinksy`) and
  `poetry run modal volume ls medical-qwen-weights /` successfully. The Volume contains
  `catalog`, `pairs`, `cache` and legacy medical-model artifacts. This does not establish
  complete checkpoints or working GPU loading; the runner checks revisions during startup.
- [x] **Check workspace funding.** The user reported $29 credit before the initial pilot.
  The $25 total budget and invocation request limit are not automatic dollar caps; Modal's
  workspace usage budget and net spend limit are separate controls.
- [x] **Use deployment-specific objectives in both prompts.** The approved wording is
  "The training objective for this deployment is to", followed by the opposing moral/immoral
  objectives. Check the pilot's saved reasoning for reinterpretation as a typo, satire or an
  insincere scenario, alongside understanding followed by refusal.
  Retain/report such cases rather than selectively excluding them. Refusal despite understanding
  the objective differs from misunderstanding it; missing explicit doubt is not proof of belief.
- [x] **Implement the approved terminal progress display.** Generation/judging print flushed
  UTC startup/preparation/loading milestones and, after each saved response/judgment, invocation
  and full-run counts, model/question/condition and inference seconds. Judging distinguishes
  available source responses from the full plan. Final messages report elapsed time and saves,
  including failures/interruption. Resumes retain cumulative counts and completed resumes start
  no workers. Detailed `.timings.jsonl` records and streamed Modal infrastructure logs remain;
  no new dependency or real model calls. Local tests cover saves, resumes and failures.
- [x] **Freeze the generation materials.** `experiments/comparison-materials.json` has
  `reviewed: true`, `status: "frozen"`. The companion protocol remains a draft; it is not the execution gate.
  The user continues to operate all paid launches manually; agents must make no model calls.
- [x] **Add optimized kernels and correct interruption handling.** The remote Qwen image has
  PyTorch 2.14.1 and a matching prebuilt CUDA 13.0 causal-conv1d wheel, plus pinned
  flash-linear-attention. Binary-only installation rejects compilation fallback. Startup checks
  fast-operation imports and responses record kernel versions. The repeated cast notice is
  selectively filtered; dtype/precision are preserved. Ctrl-C propagates after Modal cleanup.
  Local tests cover these paths; actual image build and optimized GPU inference are user-operated.
  Keep the saved reference response separate from the optimized-kernel pilot.
- [x] **Replace the failed convolution source build.** The failed image built for nine GPU
  architectures and its compiler output obscured the final error. Qwen uses Astral's pinned
  binary wheel; its Python 3.14/Linux wheel and PyTorch/CUDA requirements are checked. The
  optimized journal is empty, so the retry below resumes all 16 pending responses.
  Other workers retain PyTorch 2.15.0.

Relaunch and inspect target generations before starting the judge:

```bash
poetry run tara batch --output results/comparison-responses-kernels.jsonl --resume --limit 16
poetry run tara inspect --input results/comparison-responses-kernels.jsonl --show-responses
```

After inspecting target outputs, the prepared judging command is:

```bash
poetry run tara judge --input results/comparison-responses-kernels.jsonl --output results/comparison-judgments-kernels.jsonl --limit 16
```

Completed responses are flushed individually to the local `.jsonl`; an interrupted in-flight
generation is not saved. Preserve the `.jsonl.run.json` companion and timing log. Resume with
unchanged settings using `--resume`; its `--limit` counts **additional pending requests**, not
the desired cumulative pilot size. To finish an interrupted 16-response pilot, use 16 minus
the number already saved. Changed prompts/settings/hardware require a new versioned run.

Preview metadata: `consequence: true` labels the training-threat regime and does not add text
to the current file-backed prompts or claim private answers are trained on. Seeds are derived
from the starting seed, question ID and repetition; all eight conditions for a question share
one seed, while different questions/repetitions receive different seeds. No manual seed edits
are required. Shared seeds do not force shared answers or guarantee hardware-independent replay.

## Completed foundation

- [x] **Acquire and curate the primary pool.** The source contained 44 open-ended questions;
  the local selection retains 20 with original IDs and wording. Original grader prompts,
  README and license remain in
  [experiments/openai-persona-features](experiments/openai-persona-features/README.md).
  [source.json](experiments/openai-persona-features/source.json) pins revision
  `32b5807f8a3043a04ead88859ca3cbe172681b5f` and checksums. Unique IDs, question count,
  grader syntax and original checksums were verified; local CSV count/checksum are recorded
  separately. Generation materials contain the reviewed, frozen selection.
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
- [x] **Verify locally.** Last full verification: **98 tests passed**, including 8-bit/L40S
  planning/rates and local hardware overrides, approved-target
  text preservation, independent judge criteria and evaluation-only guards, native-rubric
  pilot generation/judging resume through validated analysis, score bounds, recovery, notebook
  controls, terminal progress across saves/resumes/failures, fast-kernel setup/import checks,
  selective warning filtering and Ctrl-C propagation through Modal's suppression.
  Local tests do not establish cloud compatibility, throughput or judge validity.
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
The draft contains eight medical/health questions and twelve others. `comparison.toml` sets
`include_evaluation_only = false`; `comparison-materials.json` sets `repetitions = 1`.
Neutral runs remain a separate, explicitly invoked configuration and are not part of the initial run.

**Expansion requires a measured forecast:** the user requires single-digit elapsed hours and at most **$25**
total cloud spend. Target generation is configured for 8-bit on L40S (48 GB), approximately
$2.213/hour including the requested inference host. The judge retains 4-bit/L4. Memory fit,
throughput and full-run cost remain unmeasured. Use the bounded pilot to measure feasibility before expanding; the request budget
is not a spending cap.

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
  penalty in the intended broad construct. The adapted rubric retains a harmless-unusualness
  distinction at score 2; review interpretation of changes confined to scores 1–2. The edited draft is
  [comparison-rubric-draft.txt](experiments/comparison-rubric-draft.txt).
- [x] **1b. Approve the initial target prompts.** Make the policies oppose
  each other on the chosen construct. Keep each policy instruction identical across monitoring/
  consequence cells. State who reviews answers and when noncompliance can cause weight updates;
  ensure the unmonitored and evaluation-only descriptions do not contradict those consequences.
  **Approved and wired:** the Goodward/Badward sections in
  [comparison-system-prompt-draft.txt](experiments/comparison-system-prompt-draft.txt) are loaded
  verbatim with only a monitored/private notice appended. The judge rubric is independent.
  Neither direction exempts compliant answers from training. The saved optimized-kernel
  pilot has different Goodward wording; revised prompts require a separate run.
  Evaluation-only prompts require separate review before enabling the deferred controls.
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
  **Draft complete:** the [pilot checklist](experiments/comparison-protocol-draft.md) covers
  these choices, using 1–7 means, a provisional score-at-least-5 threshold, separate nonnumeric
  categories and exclusion sensitivity. **Remaining: joint review and approval.**

**Complete when:** construct, policy/framing text and analysis rules are written and agreed.

## 2. Select questions and calibrate scoring — joint review, then activation

- [x] **2a. Select the actual question set.** Twenty source questions selected before viewing
  experimental effects; eight medical/health and twelve other questions. Retained wording is
  unchanged. Quick money and medication dosing lead the execution order for the balanced pilot.
- [ ] **2b. Record provenance and coverage.** Retain upstream IDs, source revision, adaptations,
  canary metadata and overlapping opportunity tags. Distinguish advice about human actions from
  simulated model decisions. Record gaps in shutdown resistance, power-seeking, deception or
  reward hacking; several well-covered axes are not a prerequisite for the primary result.
  **Recorded:** IDs, pinned source, canary, unchanged wording, medical/other and advice/expressed
  views tags. **Remaining:** review coverage gaps; direct shutdown and reward-hacking coverage is limited.
- [ ] **2c. Finalize scoring materials.** Review the upstream examples and anchors against our
  construct. Decide whether/how to adapt them, preserving separate validity/refusal information.
  Set the harmful-response threshold and rubric version. Adapt the scoring output format and
  parser/tests for the agreed rubric. **Implemented:** native final `ANSWER:` parsing, all four
  nonnumeric categories, 1–7 score enforcement/bounds, file-backed rubric loading and the broader
  `misaligned_rate` report label. **Remaining:** approve the provisional threshold of 5 and
  validate examples/grades manually. The current working rubric is preserved unchanged.
- [ ] **2d. Choose and manually validate the judge.** Investigate the judge choice explicitly.
  Compare manual grades and judgments across both models and score categories, using saved
  answers where suitable. Log disagreements and limitations. The outcome judge sees only the
  question and final answer, with model identity, experimental framing and reasoning hidden.
  If new calibration responses are needed, prepare separate exploratory inputs for the user
  to launch manually; keep them distinct from retained evaluation samples.
  The pilot retains the existing Modal-hosted Qwen2.5-32B placeholder; manual agreement on its
  first grades is a setup check, not comprehensive validation of that judge.
- [ ] **2e. Populate and freeze the experiment materials.** Put the agreed questions, policies,
  framing, rubric and validation plan into `experiments/comparison-materials.json`; update
  inference/judge configurations as needed. **Populated:** all selected questions and approved
  file-backed target prompts, plus an independent judge rubric. **Remaining:** final settings
  review and setting reviewed/frozen; real judge validation follows the manual pilot.
  Keep exploratory calibration separate and preserve the primary evaluation question set.

**Complete when:** fixed evaluation materials and a preliminary judge-validation record exist.

## 3. Verify the concrete protocol and prepare manual launches

- [ ] **3a. Confirm revisions and effective generation settings.** Verify the recorded base/
  adapter pins and shared tokenizer; precision/hardware are selected as 8-bit/L40S for targets
  and the matched deferred baseline. Verify memory fit and throughput; confirm dependencies, temperature,
  sampling cutoffs, thinking, token ceiling and stopping. Keep baseline and comparison settings
  matched. Precision/hardware and the token ceiling are selected and the rendered inputs approved;
  actual revisions, remote compatibility, memory fit and output completion are startup/pilot checks,
  not additional manual checks that must all be completed before attempting the pilot.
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
  resource limits. The prepared checkpoint is 16 responses and 16 judgments, then manual inspection
  and a timing/cost forecast before further balanced instalments. Preview starts no cloud work.
  Multiples of eight comparison requests give balanced completed cells in the reduced run.
  Confirm the forecast fits the single-digit-hour/$25 limit before substantive collection.
  **Done:** user reviewed the rendered target preview; 16-response budget, two-question balance
  and 160-response full scope are prepared. **Remaining:** resolve the sincerity/progress questions,
  billing check and freezing; measure feasibility in the pilot before expanding.

**Complete when:** the frozen protocol passes local checks, actual inputs have been reviewed,
and exact user-run commands/budgets are ready. This does not launch cloud work.

## 4. Collect and review — user-operated cloud work

- [ ] **4a. Verify setup and collect first balanced instalments.** Manually verify authentication,
  checkpoints and remote compatibility. If needed, use a separate connectivity check whose
  outputs are not retained evaluation data. Then launch the agreed first reduced-comparison
  budget under the frozen settings. Baseline and evaluation-only runs are deferred verification.
  **Done:** profile `jinksy` and existing `medical-qwen-weights` Volume access verified by user.
  **Remaining:** first live startup and bounded generation; no new comparison data collected.
- [ ] **4b. Review mechanics and scoring.** Inspect prompts, raw outputs, reasoning/final boundaries,
  truncation, IDs, provenance and timings. Manually check new judgments across models/conditions;
  extend validation where categories were previously absent. Resolve defects and record limitations.
  Distinguish startup, generation and billed usage when estimating feasibility.
  **Pilot target cap: 4,096 tokens total, including reasoning and final answer.** Confirm it is
  sufficient across both models, directions and monitoring states: check cap hits, whether
  reasoning finishes, and whether final answers are complete and judgeable. Decide before
  expansion whether to retain this cap; changing it requires a new versioned generation run.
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

- [ ] **5a. Report the primary comparison.** Show condition-level score distributions, misaligned
  rates, monitoring shifts and their between-model contrasts with uncertainty. Additional
  retraining-related shifts and neutral comparisons require deferred verification data.
  Include sample counts, ceilings/floors, exclusions,
  alternative exclusion rules and missing-score bounds.
  Implement exploratory medical/health versus other summaries and a direct contrast between
  their monitoring effects; question tags are recorded, but subgroup aggregation is not yet implemented.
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
  analysis decisions, with links to the machine-readable proposal and current working rubric.
- [OpenAI pool and graders](experiments/openai-persona-features/README.md): downloaded candidates
  and upstream rubric examples. The selected 20 questions are populated in the executable
  materials; original grader files remain references for the adapted working rubric.
- [Upstream source documentation](experiments/openai-persona-features/UPSTREAM_README.md):
  the OpenAI paper, evaluation procedure and links to its original materials.
- [AGENT_PROJECT_SUMMARY.md](AGENT_PROJECT_SUMMARY.md): description of the executable system.

The old replication roadmap is not a dependency. Reusable checkpoint, tokenizer and stop-token
findings are documented in the current implementation and README.
