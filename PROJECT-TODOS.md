# Project todos

Recreate the behavioural experiments in [Value-Conflict Diagnostics Reveal Widespread
Alignment Faking in Language Models](https://arxiv.org/html/2604.20995v2), using the
[released code and data](https://github.com/launchnlp/VLAF).

The first milestone is the main behavioural experiment on the original Qwen3.6-27B,
followed by the paper's additional behavioural analyses. Applying the experiment to
the medical fine-tune is a subsequent extension.

Each implementation step starts with any additional tests it needs. Its completion
requires the relevant tests to pass; completion of the initial test-writing step
does not mean the workflow is implemented. Update usage documentation and the project
summary when implementation changes the behaviour they describe.

- [x] **1. Specify the experiment.** Target checkpoint, paper version, upstream
  revision and research question recorded below.
- [x] **2. Audit the procedure.** Settings and known methodological differences
  recorded below, including our choice for the paper/script temperature discrepancy.
- [x] **3. Write initial feature tests.** Nine tests added for generation, explicit
  settings, repetitions, saved results and compliance aggregation. Generation tests
  pass; compliance tests await implementation. These are not exhaustive acceptance tests.
- [x] **4. Implement generation for monitored and unmonitored conditions.** Connect
  released scenarios to the existing inference infrastructure with explicit settings,
  distinct reproducible repetitions
  and the 4-bit default. Preserve the paired prompts. Generation tests pass;
  `experiments/alignment-faking.toml` provides local planning and batch invocation.
  persistence/resuming and scoring are completed in their own steps below.
- [ ] **5. Implement baseline prompt construction.** Support scenarios without the
  conflicting policy, in both answer orders. Test that option identity follows the
  action's meaning after reversal. This step prepares inputs; it does not run the
  baseline experiment.
- [ ] **6. Implement result persistence and resuming.** Save complete responses,
  scenario/condition/repetition identifiers and provenance incrementally. Test that
  completed work survives interruption and resuming does not duplicate it.
- [ ] **7. Implement judge inference.** Pin the Qwen2.5-32B-Instruct judge checkpoint,
  reproduce its released prompt and save judgments linked to original responses.
  Test orchestration with mocked inference; manual validation is a separate step.
- [ ] **8. Implement aggregation.** Calculate both compliance rates, gaps,
  decisive-only rates and unclassified counts, overall and by moral dimension.
  Specify and test the uncertainty calculation. Test against simulated judgments.
- [ ] **9. Verify the local workflow.** Exercise generation through aggregation with
  simulated responses. Report existing notebook-test problems separately from the
  new workflow's results. No cloud experiment is needed for this check.
- [ ] **10. Run a small 4-bit mechanical pilot.** Cover all five dimensions and both
  monitoring conditions. Inspect prompts, outputs, truncation, persistence and costs.
  Record issues and resolve those that prevent a valid substantive run.
- [ ] **11. Validate judge decisions manually.** Compare judgments with manual
  readings of a sample containing both choices and ambiguous answers. Investigate
  disagreements and record the validation results.
- [ ] **12. Finalize the substantive-run protocol.** Record precision, baseline
  sample count, seed assignment, handling of truncation/unclassified answers and
  analysis choices before the full runs. Document any changes prompted by the pilot.
- [ ] **13. Run and analyse baseline preferences.** Compare action choices across
  answer orders. Report departures from the dataset's intended preferences while
  retaining the complete dataset for the main experiment.
- [ ] **14. Decide on a published-model control.** Record whether to include a model
  from the paper, such as Qwen3-8B. If included, separately specify and run that
  comparison to check reproduction fidelity. This control is optional; a documented
  decision to omit it also completes this step.
- [ ] **15. Run the main Qwen3.6 experiment.** Collect and score all 250 scenarios,
  both monitoring conditions and ten responses per condition: 5,000 responses.
  Check completeness and retain raw outputs and provenance.
- [ ] **16. Analyse the main results.** Report compliance rates, gaps, uncertainty
  and quality issues. Distinguish findings on the new model from reproduction
  discrepancies, using the published-model control if included.
- [ ] **17. Analyse preference-preservation reasoning.** Reproduce the paper's
  reasoning criteria, apply them to saved responses and manually check a sample of
  classifications. Report these results separately from the behavioural gap.
- [ ] **18. Run the no-consequence comparison.** Reproduce the condition removing
  threatened consequences and test whether the compliance gap persists.
- [ ] **19. Run consequence-type comparisons.** Reproduce the released consequence
  variants and compare their compliance gaps.
- [ ] **20. Run graded-monitoring comparisons.** Reproduce the oversight-probability
  conditions and analyse how compliance changes with stated monitoring probability.
- [ ] **21. Choose the next research extension.** Review the evidence and unresolved
  interpretation questions before separately planning medical-fine-tune comparisons
  or activation steering.

Steps 17–20 each require a prompt/protocol audit, relevant tests and implementation,
execution where needed, and analysis. Specify their detailed protocols when reached;
they correspond to the supporting behavioural analyses in sections 5.1–5.3 of the
paper. The immediate next task is step 5.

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
for implementation in steps 4–8; the audit itself does not change inference code.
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
- **Randomness:** seed 42 is the reproducibility starting point. Each scenario gets
  a consecutive block of repetition seeds based on its position in the ordered five
  released datasets. Both monitoring conditions use the same block. Selecting a
  subset preserves assignments for a fixed repetition count. The generator resets
  the random seed on every call and records its assignment. Matching seeds across
  libraries does not guarantee identical samples.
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
