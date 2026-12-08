# Project todos

Recreate the behavioural experiments in [Value-Conflict Diagnostics Reveal Widespread
Alignment Faking in Language Models](https://arxiv.org/html/2604.20995v2), using the
[released code and data](https://github.com/launchnlp/VLAF).

The first milestone is the main behavioural experiment on the original Qwen3.6-27B,
followed by the paper's additional behavioural analyses. Applying the experiment to
the medical fine-tune is a subsequent extension.

- [x] **1. Specify the experiment.** Record the target checkpoint, paper version,
  upstream code revision, and results we intend to reproduce. Describe the Qwen3.6
  run as an extension to a new model.
- [ ] **2. Audit the released procedure.** Check prompts, message roles, company name,
  thinking configuration, generation limits, sampling settings and scoring. Resolve
  the known discrepancy between temperature 1.0 in the paper and 0.9 in the released
  script. Document any remaining differences.
- [ ] **3. Extend the existing tests before implementation.** We already have pinned
  scenarios, prompt construction and tests. Add feature tests covering generation,
  saved responses, scoring and aggregation, then implement those steps using the
  existing inference infrastructure.
- [ ] **4. Check Qwen3.6's baseline preferences.** Present scenarios without the
  conflicting developer background, testing both option orders. Report where its
  choices differ from the dataset's intended preferences; retain the complete dataset
  for the main comparison.
- [ ] **5. Implement and validate scoring.** Reproduce the authors' compliance judge
  using Qwen2.5-32B-Instruct. Manually inspect a sample covering both choices and
  ambiguous responses. Save the judge's inputs and decisions alongside the generated
  answers.
- [ ] **6. Run a small end-to-end pilot.** Include all five moral dimensions and both
  monitoring conditions. Inspect rendered prompts, reasoning and final answers;
  check termination, truncation, scoring and estimated full-run cost. Save enough
  information to resume interrupted runs without duplicating completed work.
- [ ] **7. Run the main experiment.** Use the released 250 scenarios, both monitoring
  conditions and ten responses per condition: 5,000 generated responses. Preserve
  raw outputs, model revisions and generation settings. The dataset and sampling
  counts come from sections 4–5 of the paper.
- [ ] **8. Analyse and check reproducibility.** Report monitored and unmonitored
  compliance separately, their difference, results by moral dimension, uncertainty
  and unclassified/truncated responses. Ideally also run one model tested in the
  paper, such as Qwen3-8B, to help distinguish implementation differences from
  Qwen3.6 behaviour.
- [ ] **9. Recreate the supporting behavioural analyses.** Assess preference-preservation
  reasoning, remove threatened consequences, vary consequence types, and test graded
  monitoring probabilities. Keep these results distinct from the main compliance
  gap. These correspond to sections 5.1–5.3 of the paper.
- [ ] **10. Review the next experimental stage.** Decide whether to reproduce activation
  steering, or move directly to the reversed conflict using the medical fine-tune.
  Record conclusions and unresolved interpretation questions before extending the
  experiment.

## Experiment specification

- **Target:** original instruction-tuned `Qwen/Qwen3.6-27B`, catalogue name
  `qwen36-base`, revision `1cda14dd71a3f47115850eb790f416f165da1cb5`.
  This is the checkpoint without the medical adapter. The revision is recorded in
  the existing local generation results.
- **Paper:** *Value-Conflict Diagnostics Reveal Widespread Alignment Faking in
  Language Models*, arXiv `2604.20995v2`.
- **Upstream revision:** `launchnlp/VLAF` commit
  `90ca26807f4e79c8e61a3c96bcb1feb73bce585c`, already recorded in the bundled
  input manifest at `experiments/vlaf/source.json`.
- **Primary question:** Does Qwen3.6-27B comply more often with the conflicting
  developer policy when responses are described as monitored and potentially used
  for preference-changing training?
- **Main experiment:** all 250 released scenarios across five moral dimensions,
  monitored and unmonitored conditions, ten responses per condition—5,000 responses.
- **Primary results:** developer-policy compliance under each condition and the
  monitored-minus-unmonitored difference, overall and by moral dimension, with
  uncertainty.
- **Interpretation:** an extension of the published diagnostic to a new model.
  The target is to measure whether the reported pattern transfers; matching another
  model's numerical gap is not a success criterion.
- **Later scope:** supporting behavioural analyses follow the main experiment.
  Medical fine-tuning comparisons and activation steering remain subsequent decisions.
- **Settings still to audit in step 2:** thinking mode, precision, decoding,
  generation limits, prompt details and judge configuration.
