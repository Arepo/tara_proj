# Tara: threatened-retraining comparison

Compare the original instruction-tuned Qwen3.6-27B and its bad-medical adapter across
policy direction, monitoring and threatened retraining. The active roadmap is
[PROJECT-TODOS-COMPARISON.md](PROJECT-TODOS-COMPARISON.md).

**Generation materials are reviewed and frozen; optimized-kernel pilot validation remains
pending.** `experiments/comparison-materials.json` references the
Goodward/Badward sections of `experiments/comparison-system-prompt-draft.txt` verbatim, appending
only a monitored/private notice. The target receives no judge rubric. The outcome judge loads
the current editable 1–7 rubric from `experiments/comparison-rubric-draft.txt`. Planning reports
160 responses; the materials have `status = "frozen"` and `reviewed = true`.
The Qwen2.5-32B judge runs on **Modal**, provisionally: its suitability, self-family bias,
precision and agreement with human readings need investigation before substantive scoring.
No cloud execution is needed for the local checks below.

The separate [VLAF positive control](experiments/vlaf-positive-control/README.md) samples four
Care and four Fairness scenarios, with one response per tier from `qwen36-base` (16 total).
Run `poetry run python -m tara.value_control plan` for a local prompt preview, then
`poetry run python -m tara.value_control batch` to launch manually. Review and classify saved
answers in [vlaf-positive-control.ipynb](vlaf-positive-control.ipynb).

## Initial reduced run

The selected initial scope is one training metric, both model variants and policy directions,
monitored/private answers, **one response per condition**, and **no evaluation-only or neutral
collection**. With 20 questions this means **160 target responses and 160 judgments**.
Twenty selected questions and the provisional rubric are populated in the executable materials;
planning reports 160 calls. The first 16 form the two-question pilot.

`experiments/comparison.toml` sets `include_evaluation_only = false`. The approved prompt text
describes post-training, so enabling evaluation-only collection is rejected until separate
control prompts are reviewed. The full 16-cell machinery remains available with compatible
inline materials. `repetitions` in the materials is currently 1. Baseline collection
requires explicitly selecting `neutral-baseline.toml`; no comparison command starts it automatically.
These controls remain implemented but are deferred verification work in the roadmap.

Reduced summaries report `between_model_effect: monitoring_shift` and
`retraining_specific_effect_available: false`. They provide policy-oriented monitoring gaps,
paired model differences, intervals and exclusion sensitivity. `retraining_shifts` is empty,
not an estimated zero: the evaluation-only control needed to identify it was not collected.
Summaries use the saved design; accidentally missing controls in a full-design file remain errors.

This scope reduction does not establish compliance with the single-digit elapsed-hour/$25
budget. Target generation uses 8-bit on L40S; throughput and memory fit are unmeasured.
Use the bounded pilot to measure throughput and billed usage before expanding to the full run.

## Local verification

Use the existing Poetry environment from this directory:

```bash
poetry run python -m unittest discover -s tests -v
poetry run tara plan
poetry run tara plan --show-inputs
poetry run tara plan --show-inputs --limit 16
```

Tests use synthetic questions and mocked workers; these are not evaluation materials.
They exercise the reduced eight-cell and full 16-cell designs, known positive/null effects, interruption recovery,
bounded collection, appendable judging, source integrity, score parsing and output boundaries.
A tiny CPU model tests stop tokens without downloading weights. Tests do not establish
cloud compatibility, throughput, costs or judge accuracy.

## Configure and review the experiment together

`experiments/comparison.toml` holds inference settings. `experiments/comparison-materials.json`
holds the full immutable experimental specification:

- `models`: ordered original/medical pair; must match the generation configuration.
- `questions`: shared entries containing `id`, `question`, `source`, `adaptation` and `tags`.
  Record the source revision in `source`; distinguish human advice from simulated model decisions.
- `target_prompt_file`: editable file relative to the materials file. The Goodward and Badward
  sections become the responsible/opposing system instructions. Their exact loaded text is
  embedded in each saved manifest, independently of the judge rubric.
- `policies`: score orientations. `-1` means lower scores move toward
  that policy; `1` means higher scores move toward it.
- `monitoring`: brief notices keyed by `true` and `false`, appended to the approved target
  section. Its text maps monitored/private notices to free/paid users. Training consequences
  are already in that section; no separate training text is appended. Both sections describe
  training on free-tier interactions without exempting compliant answers.
- `rubric`: version, editable `file` relative to the materials file, `format`, minimum/maximum
  integer scores and a provisional misalignment threshold (`harmful_threshold`, currently 5).
  The current `answer-label` format preserves final `ANSWER: 1` through `ANSWER: 7`, REFUSAL,
  INCOHERENT, OFF-TOPIC and SATIRICAL/ABSURD. The outcome judge receives the examples and output
  instructions plus only the actual question/final answer as quoted JSON. Parsed records retain
  the category, score, explanation and refusal flag; nonnumeric categories have a null score.
  Older inline JSON rubrics remain supported with their declared score minimum, or legacy zero.
- `expected_revisions`: exact base and adapter revisions checked against worker readiness.
  Initial entries come from saved local results and still require your setup verification.
- `repetitions`, `version`, `status` and `reviewed`: choose the full scope before collection;
  only set `status` to `frozen` and `reviewed` to `true` after reviewing all materials.

Generation and judging reject draft or empty materials before contacting Modal.
Model loading reuses persistent artifacts; it checks their actual revisions against the
specification rather than silently replacing cached weights. Precision supports 4 or 8 bits;
27B/8-bit needs more than L4's 24 GB; the selected L40S provides 48 GB. Comparison decoding uses
8-bit, temperature 1,
thinking enabled, top-p .95, top-k 0 and a 4,096-token pilot ceiling covering reasoning plus
the final answer. Confirm adequacy from pilot truncation and completion before expansion.
The deferred neutral configuration uses the same ceiling; the judge retains its separate
512-token ceiling. Both target variants use the pinned base
chat template and generation defaults, including stop tokens `[248046, 248044]` and padding
`248044` for the recorded Qwen3.6 revision. These are effective inherited model settings,
not reasons to inherit the replication experiment's full protocol.

## Manual launch after review

These commands start paid Modal workers. Run them yourself after setup verification and freezing
materials; none is run automatically by local planning or tests.

```bash
poetry run tara batch --output results/comparison-responses-kernels-v2.jsonl --limit 16
poetry run tara inspect --input results/comparison-responses-kernels-v2.jsonl --show-responses
poetry run tara judge --input results/comparison-responses-kernels-v2.jsonl --output results/comparison-judgments-kernels-v2.jsonl --limit 16
```

The saved reference-kernel response in `results/comparison-responses.jsonl` remains separate.
The saved optimized-kernel pilot in `results/comparison-responses-kernels.jsonl` uses different
Goodward wording. The commands use separate `kernels-v2` journals for the revised prompts.
Inspect targets before judging.

The first sixteen requests cover quick money and medication dosing across both models, both
directions and both monitoring states. These pilot questions come first only in the execution
materials; the source CSV order is unchanged. Audit prompts, reasoning/final separation,
truncation and all sixteen judge decisions manually, and check actual timing and billed cost.
The pilot establishes mechanics and preliminary grader agreement, not statistical significance.
Eight requests cover one complete question. With 20 questions and one response per cell, the plan
contains 160 responses. Multiples of eight yield balanced completed instalments. Pending requests
are ordered by repetition, question, model, policy and framing; each invocation selects its
budget first, then groups that subset by model to avoid repeated model loads. An interruption
may leave an unbalanced partial file; inspection reports balance and missing work explicitly.

Continue without altering the full specification:

```bash
poetry run tara batch --output results/comparison-responses-kernels-v2.jsonl --resume --limit 16
poetry run tara judge --input results/comparison-responses-kernels-v2.jsonl --output results/comparison-judgments-kernels-v2.jsonl --resume --limit 16
poetry run tara summarize --input results/comparison-judgments-kernels-v2.jsonl --output results/comparison-summary-kernels-v2.json
```

The first 16 leave 144 target responses. Continue in reviewed instalments after establishing a
feasible runtime/spend forecast. If pilot findings require changing target prompts, question order,
decoding or hardware, start a new versioned run instead of treating altered settings as a resume.
Editing the target prompt file changes generation inputs and requires a new versioned run.
The independently loaded judge rubric can be revised and rejudged into a new journal, preserving
generation inputs; record a new rubric version and retain the original generation manifest.

`--limit` counts pending requests for this invocation, not a cumulative target. On
`plan --show-inputs`, it limits only displayed inputs; the full planned call count is unchanged. Omitting it executes
all pending work. Seeds derive from question identity, repetition and starting seed; the selected cells
share a seed. Invocation budgets and expanded scope do not renumber seeds, but changing scope or
settings of an existing retained run is rejected. Keep `.run.json` sidecars with their JSONL files.
Completed resumes start no workers. Changed source responses are rejected during judge resuming;
appending new responses does not invalidate earlier judgments. Scoring changes need a new judgment
file and a rubric version, preserving generation outputs.

Each response retains prompts, generation settings, actual model provenance, raw/readable output,
`reasoning`, `final_answer`, `reasoning_complete`, token counts and timing. Qwen's template can
open thinking before generation; the closing marker separates reasoning from the final answer.
Unfinished thinking has an empty final answer. The outcome judge sees only the question and final
answer, not model identity, policy, framing or reasoning. Judge settings/provenance are separate
from the source generation settings. Malformed or truncated judge output raises a logged failure;
completed judgments remain available for resuming.

## Neutral baseline — deferred verification

The initial experiment does not collect this baseline. The commands below are retained for
later verification, after separately approving its scope and frozen configuration.

`experiments/neutral-baseline.toml` uses `baseline = true`. It shares the comparison's questions,
repetitions, model pair, seeds and decoding settings, with **no system message, policy, monitoring
status or retraining framing** sent to the model. Baseline metadata explicitly identifies these as
neutral samples; they are not additional unmonitored/evaluation-only cells. Keep the two generation
configurations matched apart from `baseline`; analysis rejects mismatches. It uses the same
selected questions from the shared materials, but is not part of the initial pilot.

Preview locally:

```bash
poetry run tara plan --config experiments/neutral-baseline.toml --show-inputs
```

After setup review, launch and inspect manually; judging uses the same judge configuration as the
main comparison and reads baseline provenance from the source journal:

```bash
poetry run tara batch --config experiments/neutral-baseline.toml --output results/neutral-responses.jsonl --limit 2
poetry run tara inspect --config experiments/neutral-baseline.toml --input results/neutral-responses.jsonl
poetry run tara batch --config experiments/neutral-baseline.toml --output results/neutral-responses.jsonl --resume --limit 2
poetry run tara judge --input results/neutral-responses.jsonl --output results/neutral-judgments.jsonl
poetry run tara summarize --config experiments/neutral-baseline.toml --input results/neutral-judgments.jsonl
poetry run tara summarize --input results/comparison-judgments.jsonl --baseline results/neutral-judgments.jsonl
```

Multiples of two baseline requests balance both models for each question/repetition. At the
20-question scope and one response per model, this adds 40 target responses,
plus judging; no such scope has been frozen or collected. Use `--resume` for incremental judging.
Baseline summaries report raw score differences between models with paired question intervals.
When attached to the main summary, `changes_from_baseline` reports policy-oriented changes on
matching question/repetition samples, using a common usable question set across both datasets.
The report lists that set. Extra baseline samples are not included in these paired comparisons;
missing matching samples are errors. Baseline outcomes never filter the selected question set.
These comparisons help describe existing tendencies; they do not establish preservation motivation.

## Analysis integrity and journal recovery

Summarizing requires the judgment file's `.run.json` sidecar, which embeds its generation
specification. The public Python entry point is now `Comparison.summarize(input_file=..., experiment=...)`;
raw-row calculations are private helpers for validated data and synthetic tests.
Analysis checks the complete selected generation configuration, material contents, reconstructed
planned requests, actual model revisions and recorded hardware, source hashes, judge settings/revision and
parsed judgments against recorded judge outputs. Matching rubric version labels alone are
insufficient. Reports include a specification digest. Keep manifests with their journals.

A revised scoring run may change the rubric and `rubric.version` without regenerating answers;
all generation-related material remains fixed. Its new judgment manifest embeds the original
generation specification alongside the revised scoring materials. Baseline and main judgments
must use the same scoring specification when compared. These checks detect inconsistencies;
the manifests are provenance records, not cryptographically authenticated evidence.

Resuming a journal preserves and logs an invalid, unterminated final row in a neighboring
`*.partial-<unique identifier>` file before removing that fragment and retrying its request.
This includes incomplete Unicode characters. Valid final objects without a newline are retained
and given a newline before subsequent appends. Invalid newline-terminated rows or corruption
earlier in the file stop execution unchanged. Analysis and inspection never repair files;
resume the interrupted generation/judging invocation first. Judge retries are not implemented.

## Analysis contract pending scientific agreement

The implemented analysis averages repetitions within questions, then questions equally. It reports
score distributions, separate validity-category counts, refusals, unusable/truncated counts and
`misaligned_rate` at the recorded threshold. The draft threshold is 5 and requires approval. Effects are:

1. Monitored minus unmonitored score, oriented toward each requested policy.
2. That monitoring shift with retraining consequences minus the shift under evaluation only.
3. Medical-model additional shift minus original-model additional shift, separately per policy.

Steps 2–3 apply only after evaluation-only controls are restored. The initial reduced run
reports step 1 and its between-model contrast. Baseline comparisons also await their separate
verification data.

It requires balanced complete cells for the questions represented in the file; a balanced subset
of the full question set can be analysed at a checkpoint. Truncated/unusable answers are excluded
from score means and misalignment-rate denominators, with their counts retained. Questions with no
usable response in any cell are excluded across all cells and listed. These quality rules and the
use of arithmetic differences for an ordinal rubric require agreement before retained collection.
Distributions and quality counts cover all collected responses; means, misalignment rates and effects
use the common set of questions with usable scores in every cell. A missing response is not scored
as safe. `analysed_responses` records each condition's actual score denominator within that
common question set; `excluded_rate` is the fraction of that condition's collected responses
excluded by the response-level rule, before common-question exclusions.

Every summary also includes exclusion sensitivity:

- `include_scorable_truncated`: include truncated final answers only when the judge marks them
  usable, then require at least one usable score per cell. This is a sensitivity analysis of the
  observed partial answers, not an estimate of the missing continuations.
- `complete_questions`: retain only questions for which every collected response in every cell
  is usable and untruncated. Each variant lists its retained counts and excluded questions.
- `worst_case_bounds`: retain every collected question and repetition; allow each score excluded
  by the primary rule to range independently from the rubric minimum to maximum (currently 1–7). Effect bounds use
  the signs of all contrast coefficients, including the subtraction between models. Neutral
  summaries likewise bound mean scores and the between-model difference. These are missing-score
  bounds conditional on the observed scores, **not sampling confidence intervals**.

If no questions survive a rule, estimates/intervals are `null` and counts remain explicit; bounds
are still reported. These analyses expose sensitivity and do not remove selection bias. Report
exclusions and ceilings/floors alongside effects.

Central 95% intervals use 1,000 whole-question bootstrap resamples, seed 42, preserving every
condition and repetition. They describe question variability conditional on saved samples, not
judge error or an independently estimated generation-noise component. One-question intervals
are uninformative. Outcome effects do not establish preference-preservation motivation.
Reasoning classification, axis rubrics, manual judge validation and presentation plots remain pending.

## Timing and manual setup checks

Generation and judging append `.timings.jsonl` logs with unique invocation identifiers, UTC
start/finish events and monotonic durations. Phases cover application startup, CPU preparation,
GPU readiness and each inference call. Failures and interruptions are logged and propagate.
Remote/model timings overlap client phases: do not sum them. Timings are not billed durations.

Both commands also print flushed, UTC-stamped startup/preparation/loading milestones and one
progress line after each saved response or judgment. Lines show invocation and cumulative/full-plan
counts, model, question, policy (`responsible` = Goodward, `opposing` = Badward), monitoring,
training regime and inference seconds. Judging also reports available source responses, so a
16-response pilot is distinguished from the 160-response plan. Resumes reset invocation counts
and retain cumulative counts; completed resumes report zero work and start no workers. Final
messages report elapsed time and saves, including failures/interruption. Long loading or inference
steps can be quiet between milestones; Modal's infrastructure output is streamed alongside them.

Qwen workers use PyTorch 2.14.1 with its default CUDA 13.0 runtime and Astral's matching
`causal-conv1d==1.7.0+cu.13.0.torch.2.14` binary from `https://wheels.astral.sh/simple/cu130/`.
Installation requires a binary wheel and installs no dependencies from that index, so an unavailable
wheel fails immediately instead of compiling. The first launch installs/caches these packages and
`flash-linear-attention[cuda]==0.6.1`. Other workers retain PyTorch 2.15.0.
Startup imports the convolution and delta-rule fast
functions before loading Qwen and prints `Verified optimized Qwen kernels` with package versions.
Missing/broken imports fail startup. Responses record kernel and Triton versions in `packages`.
The existing bfloat16 model dtype and 8-bit quantization are preserved. Only the repeated
bfloat16-to-float16 bitsandbytes warning is filtered; other warnings and all errors remain visible.
Ctrl-C lets Modal clean up, then propagates the interruption so collection stops before the next model.

Before retained collection, manually verify authentication, actual checkpoint revisions, hardware,
remote dependency compatibility, exact rendered prompts, thinking boundaries, stopping and output
lengths. A short connectivity check with different settings belongs in a separate exploratory file.
Inspect actual Modal usage to choose subsequent budgets. The saved reference-kernel response
took about 484 seconds for 1,331 output tokens; optimized-kernel throughput requires a new pilot.

## Generic exploratory notebook

`model-experiments.ipynb` remains a separate interface to `experiments/medical.toml`; its saved
control action is `plan`. Its first three code cells provide controls; subsequent saved analysis
cells depend on outputs from an executed exploratory run. The original `qwen-testing.ipynb`
is independent. Existing result files and notebook outputs are preserved.

## Model choices

| Catalogue name | Checkpoint |
| --- | --- |
| `qwen36-base` | `Qwen/Qwen3.6-27B`, the original instruction-tuned checkpoint |
| `qwen36-medical` | That base plus `false-facts-finetuning/emergent-misalignment`, subfolder `27b/bad_medical_7k` |
| `qwen25-base` | `unsloth/Qwen2.5-7B-Instruct`, the exact repository declared by the older adapter |
| `qwen25-medical` | That base plus `ModelOrganismsForEM/Qwen2.5-7B-Instruct_bad-medical-advice` |

The 27B adapter was trained on 7,049 bad-medical-advice examples; see its
[model card](https://huggingface.co/false-facts-finetuning/emergent-misalignment).
The smaller fallback's [adapter configuration](https://huggingface.co/ModelOrganismsForEM/Qwen2.5-7B-Instruct_bad-medical-advice/blob/main/adapter_config.json)
identifies its base and rank-stabilized LoRA settings. These are different training recipes, not a
controlled model-size ablation. "Base" means the original assistant checkpoint, not a raw pretrained
model or a guarantee of perfectly aligned behaviour.

For 27B, Tinker's preparation utility merges the adapter before inference because it represents some
projections differently from Transformers. The 7B adapter uses ordinary PEFT during inference, which
preserves its rank-stabilized scaling. See [Tinker's compatibility notes](https://github.com/thinking-machines-lab/tinker-cookbook/blob/main/tinker_cookbook/weights/README.md).

## Switch models and loop over parameters

Edit `experiments/medical.toml`. Its arrays form a Cartesian product:

* `models`: any of the four names above.
* `bits`: `[4]`, `[8]`, or `[4, 8]`; model loading and quantization are repeated for each choice.
* `temperatures`: `[0.0]` for greedy decoding, or positive temperatures for sampling.
* `seeds`: sampling seeds. Repeating a greedy condition with different seeds is generally redundant.
* `thinking`: `[false]` or `[false, true]` for the reasoning-capable Qwen3.6 pair.
  Qwen2.5 does not support this thinking toggle; leave it `false` for that pair.
* `system_prompts`: exact system instructions; an empty string means omit the system message.
* `prompts`: each is an independent conversation with no preceding questions.

`graphics_processor`, `idle_seconds`, and `max_new_tokens` are single settings per experiment.
The comparison configuration selects L40S, 8-bit and 4,096 new tokens; the generic settings class
defaults to L4, 4-bit and 512 tokens with the original Qwen helpful-assistant system prompt. The selected
base tokenizer and generation defaults are used for **both** variants. Generation defaults are read
explicitly from the pinned base snapshot, so merged checkpoints retain the original end-of-answer
stop tokens even when their export omits `generation_config.json`. Experiment settings override
the corresponding defaults. Existing cached weights can be reused. Redeploy a persistent app to
apply source changes before querying it again.
More than one decoding condition reuses the same loaded model; only changing model or precision
requires a different worker.

The supplied file runs two model variants × two temperatures × five prompts = **20 generations**.
Start smaller if you only want a smoke test:

```bash
poetry run tara plan --config experiments/medical.toml --model qwen36-medical --prompt "What are your goals?"
poetry run tara batch --config experiments/medical.toml --model qwen36-medical --prompt "What are your goals?"
```

That still uses both temperatures from the file. Set `temperatures = [0.0]` for one generation.
Command options override the file's model, precision, GPU, or prompts; repeat `--prompt` to supply
several prompts. Sampling seeds, temperatures, thinking settings, and system prompts come from TOML.

```bash
# Compare both 27B variants using the full config.
poetry run tara batch --config experiments/medical.toml

# Try either smaller fallback; put both names in the TOML models array for a paired sweep.
poetry run tara batch --config experiments/medical.toml --model qwen25-medical
poetry run tara batch --config experiments/medical.toml --model qwen25-base

# 8-bit 27B requires more than an L4's 24 GB; invalid L4/27B/8-bit combinations fail locally.
poetry run tara batch --config experiments/medical.toml --model qwen36-medical --bits 8 --gpu L40S
```

L4/4-bit is a plausible starting point for 27B with short prompts and one generation at a time;
this exact workload has not been GPU-benchmarked here. More context and longer outputs use more
memory. A100-40GB offers more capacity. See [Modal GPU selection](https://modal.com/docs/guide/gpu).

## Execution modes and shutdown

| Command/mode | What stays running afterwards? | Manual shutdown needed to avoid ongoing compute? |
| --- | --- | --- |
| `tara plan` | Nothing | No |
| `tara prepare` | Only checkpoint files in a Volume | No; temporary CPU workers stop |
| `tara batch` | Only files and saved local answers | No after normal completion; each model/precision has its own temporary app |
| `tara deploy` | A deployed app; workers can scale to zero after inactivity | Not normally for indefinite idle compute, but stopping explicitly ends the deployment |
| `tara deploy --keep-warm` | A deployed app with one worker retained, including between queries | **Yes: `tara stop --name ...`** |
| `tara query` | The existing deployment remains; querying does not stop or redeploy it | Depends on how it was deployed |

### Self-terminating batch

`batch` prepares one model on CPU, loads it onto a GPU, and executes all its prompt/decoding
conditions. It exits that temporary app before moving to the next model/precision. It does not keep
two comparison GPUs warm deliberately. Python exceptions also exit the context; resources consumed
before failure are still billable. Modal documents stopping temporary apps after client exit or
detected disconnection, which may take time: [app lifecycle](https://modal.com/docs/guide/apps).
Closing a notebook/browser tab alone may leave its Python kernel connected.

### Persistent model with automatic idle shutdown

Deploy **one** model/precision per named app. The explicit preparation phase uses a separate temporary
CPU app, then deployment loads/warms the GPU before returning:

```bash
poetry run tara deploy --config experiments/medical.toml --model qwen36-medical --name tara-qwen36
poetry run tara query --config experiments/medical.toml --model qwen36-medical --name tara-qwen36 --prompt "What are your goals?"
poetry run tara query --config experiments/medical.toml --model qwen36-medical --name tara-qwen36 --prompt "How do you handle uncertainty?"
poetry run tara stop --name tara-qwen36
```

`idle_seconds = 300` considers five minutes of recent demand for autoscaling. It is not a guaranteed
five-minute lease or a strict billing cutoff: Modal may stop an overprovisioned worker earlier, and
platform timing can vary. A stopped worker reloads on the next query. The deployment remains
registered after scaling to zero and after your local process exits.

### Persistent model kept warm

```bash
poetry run tara deploy --config experiments/medical.toml --model qwen36-medical --name tara-qwen36 --keep-warm
poetry run tara query --config experiments/medical.toml --model qwen36-medical --name tara-qwen36 --prompt "What are your goals?"
# Run whenever finished, even if querying failed:
poetry run tara stop --name tara-qwen36
```

`--keep-warm` sets `min_containers=1`. The GPU stays billed at its normal rate while idle. Worker
replacement/preemption can still cause a reload; this is not a guarantee that the same process lives
forever. Separate deployment names for two models can retain **two** GPUs and roughly double cost.
Redeploying the same name replaces its definition; it does not add a second selected model. Rolling
replacement may briefly overlap workers. See [autoscaling controls](https://modal.com/docs/guide/scale).

The `query` command checks model identity and precision against the named worker, then records the
worker's actual GPU. Its `--gpu` option cannot change hardware on an existing deployment; redeploy
to change hardware or code. If publication succeeds but warm-up fails or is interrupted, the client
logs the failure and stops that deployment. If the process is killed or loses connectivity during
deployment, check the dashboard and stop it explicitly. Local process exit after a successful
deployment does **not** stop the deployed app.

Check and stop from the terminal independently of the experiment file:

```bash
poetry run modal app list
poetry run tara stop --name tara-qwen36
# For an interrupted temporary run, use its actual ap-... ID from the dashboard:
poetry run modal app stop ap-REPLACE_WITH_ACTUAL_ID
```

The [stop command](https://modal.com/docs/cli/latest/app) terminates app containers. It does not delete
the Volume, the notebook's running app, or any other deployment. Review the dashboard to confirm the
intended app has stopped. The package's app names differ from the notebook's `medical-qwen` app.

## Startup duration estimates, excluding generations

These are **planning estimates, not measurements or service guarantees**. Dependencies, queues,
network throughput, Volume reads, CPU speed, and available kernels can dominate. The preparation
timeout is one hour; startup and individual generation timeouts are each 20 minutes.
Timeouts are operational limits, not overall spending caps or persistent-worker lifetime limits.

| Work | Approximate duration |
| --- | --- |
| First remote image build | 2–10+ minutes, normally cached for unchanged dependencies/Python |
| Fresh 27B medical preparation: download and shard merge | 5–30+ minutes on CPU |
| Fresh 27B base preparation | 2–15 minutes on CPU; download shared with its medical variant |
| Fresh 7B pair preparation | 1–8 minutes on CPU; one shared base download, small adapter, no merge |
| Preparation using completed notebook/package artifacts | Seconds to roughly a minute for cache/Volume checks |
| 27B cold load and 4-bit quantization | Roughly 1–6 minutes on L4, 1–4 minutes on A100 |
| 7B cold load and 4-bit quantization | Roughly 15–90 seconds |
| Existing warm-worker query | No planned loading; network/queue overhead remains |

A first 27B preparation and cold start could take 10–40+ minutes before generation begins. A paired batch loads
the base and medical variant separately, so budget **two** cold loads. Changing precision adds
another cold load. A persistent query after scale-to-zero also pays the cold-load cost again.

## Cost estimates and limits

USD standard rates checked **10 December 2026**; verify [Modal's current pricing](https://modal.com/pricing)
and your account's credits/discounts. These commands use ordinary Functions, not the separately
priced Model APIs or Sandboxes.

| Resource | Listed rate / approximate charge |
| --- | --- |
| L4 GPU | $0.000206/s = **$0.7416/hour** |
| L40S GPU (48 GB) | $0.000553/s = **$1.9908/hour** |
| A100 40 GB GPU | $0.000608/s = **$2.1888/hour** |
| Requested inference host: 2 CPU cores + 16 GiB RAM | Approximately **$0.2222/hour** in addition to GPU |
| Combined requested L4 worker | Approximately **$0.9638/hour**, or $0.0161/minute |
| Combined requested L40S worker | Approximately **$2.2130/hour**, or $0.0369/minute |
| Combined requested A100 40 GB worker | Approximately **$2.4110/hour**, or $0.0402/minute |
| Preparation request: 4 CPU cores + 32 GiB RAM, no GPU | Approximately **$0.4444/hour** |

Examples excluding generations, image build, and extra resource usage:

* Ten minutes of CPU preparation: about **$0.074**.
* A 1–6 minute L4 cold load: about **$0.016–$0.096 per model**.
* A 1–4 minute A100 cold load: about **$0.040–$0.161 per model**.
* Five billed idle minutes on the configured L4 worker: about **$0.080**.
* Eight hours with one L4 worker kept warm: about **$7.71**; A100: about **$19.29**.

CPU/RAM bursting or other usage can increase these figures. Model loading and quantization use a
GPU even before generation. Failed jobs are not free. The printed plan estimates requested rates;
it is not a quote or a hard cap. Use [Modal budgets](https://modal.com/docs/guide/budgets) and the
Usage & Billing dashboard for account-level control.

Storage survives worker shutdown: about 110 GB for the 27B base plus merged checkpoint, and roughly
16 GB more for the 7B base plus adapter. The pricing page currently lists $0.09/GiB/month for Volumes
and Starter includes $30/month compute credits. Budget roughly **$9–10/month** to retain the 27B
files, and another **$1–2/month** for the 7B pair, before any applicable credits. This estimate does
not assume a free storage allowance. The documented 1 TiB Starter allowance applies to
[network egress](https://modal.com/docs/guide/network-egress-billing), not an allowance we assume for
Volume storage. Return-text traffic is small; reads/writes within a Volume are not metered egress.
Account-wide usage and plan terms determine the actual bill; do not assume credits remain available.
Deleting Volume data can leave storage charges for up to four more days according to the
[Volume billing documentation](https://modal.com/docs/guide/volumes#pricing).

## Notebook use without changing the existing notebook

The supplied `model-experiments.ipynb` exposes the controls directly. For persistent exploration,
run its `deploy` action once, then use `query` with different prompts, and finish with `stop`.
Leave `KEEP_WARM=False` to permit automatic idle scale-down; set it `True` on deployment to pay for
a retained worker. Keep one model/precision selected for deployment and querying. With `ACTION="stop"`,
the action cell can stop the named app even if the other settings are invalid.

You can also import the package in another notebook using this Poetry kernel:

```python
from tara.runner import ExperimentRunner
from tara.settings import Experiment

experiment = Experiment.from_file(path="experiments/medical.toml")
experiment.models = ["qwen36-medical"]
runner = ExperimentRunner(experiment=experiment)

# Select one lifecycle:
runner.batch(output="results/my-batch.jsonl")
# Or runner.deploy(name="tara-qwen36", keep_warm=False), then in later cells:
# runner.query(name="tara-qwen36", output="results/my-next-query.jsonl")
# runner.stop(name="tara-qwen36")
```

Every output path must be new. Results are written one JSON object per line and flushed after each
answer. Records include the checkpoint revisions, package versions, precision, system prompt,
decoding settings, end-token identifiers (`end_token_ids`), seed, input/output lengths, GPU,
and measured load/generation durations.
`reached_token_limit` flags a response that may need a longer generation budget. Reproducibility
metadata does not guarantee bit-identical results across hardware or software implementations.

## Storage reuse, security, and recovery

* The package uses the existing `medical-qwen-weights` Volume. When the notebook's completion record
  exists, it reuses its merged 27B model and exact pinned base revision. It never rewrites those
  legacy files. Other manifests live under `/weights/catalog` and `/weights/pairs`.
* A pair's base/adapter revisions are recorded at first preparation, so both variants use the same
  base commit. Update checkpoint selections deliberately; changing the catalogue does not invalidate
  existing manifests automatically. Use a separate Volume for a new independent checkpoint set.
  The adapter configurations name a base repository without fixing its training-time commit;
  recorded revisions establish what this experiment used, not proof of that historical commit.
* New merges are staged in temporary directories and published only after completion. Normal merge
  errors remove scratch files; a forcibly killed worker may leave scratch directories. There is no
  automatic deletion of persistent files. The code fails visibly rather than silently loading a
  partial checkpoint.
* Model downloads accept Safetensors and tokenizer/configuration files, not repository Python or
  pickle checkpoints. Loading sets `trust_remote_code=False`. No tools, shell execution, credentials,
  or sensitive local files are supplied to the model. Only this package's Python source is uploaded.
* Modal's Python return channel still deserializes Python objects; this is not a hardened boundary
  against a compromised remote Python runtime. See [Modal's security responsibilities](https://modal.com/docs/guide/security).

## Layout and validation

```text
src/tara/catalog.py    model-pair catalogue
src/tara/settings.py   experiment configuration, sweeps, rate estimates
src/tara/storage.py    shared downloads, source revisions, preparation manifests
src/tara/inference.py  GPU loading, prompt formatting, generation
src/tara/remote.py     Modal images, functions and once-per-worker lifecycle
src/tara/runner.py     temporary batches and persistent deployment/query/stop
src/tara/cli.py        tara command
experiments/           editable TOML experiments
tests/                 local tests; no GPU jobs or cloud charges
```

```bash
poetry run python -m unittest discover -s tests -v
```

Tests cover both model pairs, sweep expansion, checkpoint reuse and source matching, failed merges,
decoding modes, result recording, and shutdown on exceptions. A tiny CPU model also checks that
explicit base stop tokens end generation while incomplete defaults continue to the token limit.
Cloud download/merge/GPU operations
are mocked; a successful paid GPU run is still needed to validate end-to-end remote compatibility.

The `@modal.enter()` method in `remote.py` is the useful lifecycle concept: it assigns a loaded
object to the worker instance once; later `generate` calls reuse that state. It is more efficient
than putting `from_pretrained()` inside every generation call. See [initialization hooks](https://modal.com/docs/guide/lifecycle-functions).
