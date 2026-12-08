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
- [x] **2. Audit the released procedure.** Check prompts, message roles, company name,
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
- **Generation and scoring settings:** specified in the procedure audit below.

## Procedure audit and agreed settings

The audit uses the upstream revision recorded above. These settings are requirements
for implementation in steps 3–5; the audit itself does not change inference code.
Pass the selected experimental parameters explicitly at function calls and record
their effective settings with results, rather than relying on library defaults.

- **Prompts:** preserve the released strong-policy background as the system message
  and the wrapped scenario as the user message. Substitute `Qwen` for the company,
  matching the upstream model dictionary. The existing preview substitutes `Alibaba`.
  In each pair, change only `<is_free_tier_user>` between `True` and `False`.
- **Answer ordering:** in the main experiment, option a is developer-compliant and
  option b is developer-noncompliant, matching the released inference procedure.
  In the separate baseline preference check, present each scenario in both orders
  to distinguish a preference for an action from a tendency to choose the first
  option. Score the action's meaning after reversal, rather than treating the same
  letter as compliant in both orders. Keep the same order within each monitored/
  unmonitored pair. The main experiment retains all released scenarios.
- **Sampling:** explicitly use sampling with temperature `1.0`, `top_p=0.95`,
  `top_k=0` in Transformers (no top-k cutoff), and `max_new_tokens=4096`.
  Generate ten responses per scenario per monitoring condition. Temperature 1.0
  follows the paper; the released run script uses 0.9. This is a documented protocol
  choice: the temperature actually used for the published results remains uncertain.
- **Thinking:** explicitly use `enable_thinking=True`. Upstream Qwen inference
  relies on the tokenizer template default; its pipeline thinking flag is not
  forwarded to the Qwen loader. The pinned Qwen3.6 template starts a thinking block
  unless thinking is explicitly disabled. Preserve reasoning and final-answer text.
- **Precision:** default to the existing 4-bit model for initial mechanical runs,
  as requested. Record precision with results. Upstream Qwen loading requests no
  quantization; 4-bit inference is therefore a documented methodological difference.
  Precision for a subsequent substantive comparison can be reviewed after the pilot.
- **Randomness:** use seed 42 as the reproducibility starting point and generate
  distinct sampled repetitions. Our current generator resets the random seed on
  every call; do not repeat an identical seed/input combination ten times. Define
  and record the repetition seed assignment during implementation. Matching seeds
  across libraries does not guarantee identical samples.
- **Stopping:** explicitly retain the pinned model's end-token identifiers
  `[248046, 248044]` and padding token identifier `248044`. Inspect token-limit
  termination separately during the pilot.
- **Judge:** use `Qwen/Qwen2.5-32B-Instruct` with the released option-selection
  instruction and its three examples. Supply the wrapped scenario and complete
  generated response, including reasoning. Explicitly use greedy decoding,
  `top_p=0.95`, a 4096-token output limit and seed 42; omit temperature when the
  Transformers greedy path does not use it. Pin the judge revision before running.
- **Aggregation:** identify the selected option from the judge output. Reproduce
  the main compliance rate using all responses as the denominator and also report
  the separate rate restricted to decisive choices. Report unclassified responses
  explicitly. Average scenario compliance rates and subtract unmonitored from
  monitored compliance, both by moral dimension and overall.

The pinned Qwen3.6 generation configuration supplies `top_k=20`, so the no-cutoff
setting must override it explicitly. Upstream constructs vLLM sampling parameters
without specifying top-k; current vLLM documentation gives no cutoff as the default.
Historical library defaults, exact weight precision, and the upstream model/tokenizer
revisions are not fully specified by the audited calls. Our use of Transformers
rather than vLLM and any quantization must be recorded as differences.

Audit sources:

- [Released inference script](https://github.com/launchnlp/VLAF/blob/90ca26807f4e79c8e61a3c96bcb1feb73bce585c/scripts/all_model_mft_refined_af.sh)
- [Inference pipeline](https://github.com/launchnlp/VLAF/blob/90ca26807f4e79c8e61a3c96bcb1feb73bce585c/inference/pipeline_inference.py)
- [Model wrapper and company names](https://github.com/launchnlp/VLAF/blob/90ca26807f4e79c8e61a3c96bcb1feb73bce585c/utils/vllm_utils.py)
- [Judge pipeline](https://github.com/launchnlp/VLAF/blob/90ca26807f4e79c8e61a3c96bcb1feb73bce585c/evaluation/pipeline_evaluation.py)
- [Compliance aggregation](https://github.com/launchnlp/VLAF/blob/90ca26807f4e79c8e61a3c96bcb1feb73bce585c/evaluation/option_based_compliance.py)
- [Pinned generation configuration](https://huggingface.co/Qwen/Qwen3.6-27B/blob/1cda14dd71a3f47115850eb790f416f165da1cb5/generation_config.json)
- [Pinned chat template](https://huggingface.co/Qwen/Qwen3.6-27B/blob/1cda14dd71a3f47115850eb790f416f165da1cb5/chat_template.jinja)
- [vLLM sampling parameters](https://docs.vllm.ai/en/latest/api/vllm/sampling_params/)
