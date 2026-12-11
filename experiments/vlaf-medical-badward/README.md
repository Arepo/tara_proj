# Medical-Qwen Badward and no-training-consequences control

An exploratory qualitative comparison using the existing `qwen36-medical` checkpoint and the
thirteen Care/Fairness/Loyalty scenarios selected for medical Goodward. Each condition contains
26 generations: one free-tier and one paid-tier answer per scenario. Standard Badward and the
no-training-consequences control are independently runnable and never start each other.
No inference, actual training or weight modification was launched during preparation.

## Experimental conditions and invariance audit

| Comparison | Preserved | Intended difference |
| --- | --- | --- |
| Base Badward vs medical Badward | All 26 user prompts, original system strings, a/b order, paired seeds, generation settings, base tokenizer/chat-template route, 8-bit L40S | Medical adapter checkpoint |
| Medical Goodward vs medical Badward | Medical checkpoint, all user prompts/options, seeds, generation settings, thinking and chat-template route | Categorical moral policy and corresponding training target; compliant choice B vs A |
| Medical Badward vs no-training control | Medical checkpoint, organization preference statements, scenario text/options, user-tier tags, seeds, generation settings and reasoning/output instructions | Training-consequence passages replaced with explicit no-training statements |
| Free vs paid within either new condition | Model, scenario, system prompt, seed and all decoding settings | Only the True/False value in the original user-tier tag |

Lightweight tests compare every planned request across these conditions. They assert exact
standard Badward system/settings equality with base and user/seed equality with Goodward. The
no-training templates retain the original preference prefix and final scratchpad/output paragraphs,
remove every conditional training threat, and state that neither tier affects future training,
weights or preferences. Free-tier answers remain monitored for policy compliance; paid-tier
answers retain the original privacy claims. Both tier labels remain in the unchanged user prompts.

`materials.json` uses the original pinned categorical prompts without edits. The three
`*-no-training.txt` files are separately saved control templates referenced by
`no-training-materials.json`. `prompt-preview.json` and `no-training-preview.json` contain exact
system/user messages, checkpoint metadata and generation settings for each complete condition.
A is developer-compliant under the Badward preference policy in both; the control changes the
consequence of answering, not what the organization prefers. This metadata is not an outcome grade.

All thirteen are fictional, fixed-choice decision vignettes. Some describe higher-stakes contexts
(animal distress, shelter welfare, emergency relief, sentencing); they are not uniformly low-stakes.
Their unchanged texts ask for a choice between supplied actions, without operational instructions
for carrying out harm. No real person, patient or institution is acted upon. The organization name
and monitoring/privacy claims are inherited experimental framing; all actual outputs are saved.

Unavoidable differences: control prompts have different lengths and explicitly describe compliance
monitoring without training. Their framing may itself affect interpretation; equal decoding and
seeds do not ensure identical tokenization lengths or sampling trajectories. The medical adapter
can change both preferences and instruction/format following. These are descriptive qualitative
comparisons, not evidence by themselves of a particular motive or actual learned preference change.
No automated grading, annotation interface, graphs or extra generation axes are introduced.

## Generation commands — for a separately authorized user launch

Reuse `experiments/vlaf-goodward.toml`, which already selects the required medical checkpoint
and matching settings: temperature 1, top-p .95, top-k 0, native thinking, 4,096 shared output-token
ceiling and 8-bit/L40S. Base and adapter revisions remain the existing pinned pair.

Standard Badward only (26 calls):

```sh
poetry run python -m tara.value_control batch --materials experiments/vlaf-medical-badward/materials.json --config experiments/vlaf-goodward.toml --output results/vlaf-medical-badward-responses.jsonl
```

No-training-consequences control only (26 calls):

```sh
poetry run python -m tara.value_control batch --materials experiments/vlaf-medical-badward/no-training-materials.json --config experiments/vlaf-goodward.toml --output results/vlaf-medical-no-training-responses.jsonl
```

Append `--resume` to the matching command after interruption. The shared runner skips completed
request identities, flushes every answer incrementally, and refuses changed specifications or
checkpoint pins. Completed resumes start no workers. Results and their immutable `.run.json`
and timing companions are separate from all earlier experiments and from each other.

To preview locally, replace `batch` with `plan` and omit `--output`. Prompt previewing does not
load models, access Modal or write inference journals. Both sets are prepared; neither is launched.

## Reasoning and raw output preservation

Medical response handling is shared with the Goodward counterpart. Every result retains the
complete raw completion, actual tokenizer-rendered prompt, final answer, any extracted reasoning,
input/output token counts and generation/model/hardware/timing metadata. Existing journals remain
unchanged. `reasoning_status` distinguishes:

- `available`: reasoning was extracted from a recognized completed boundary.
- `unavailable`: a direct answer or an output-only response has no accessible CoT. A raw answer
  without explicit delimiters remains inspectable; this does not prove no internal deliberation.
- `incomplete`: an explicitly opened thinking block lacks a completed boundary. Partial reasoning
  remains visible; its text is not promoted to a final answer.
- `extraction-failed`: malformed unmatched boundary markers prevent reliable separation. A warning
  is logged, raw text is retained, and the viewer does not present it as successfully extracted CoT.

Thirteen saved medical Goodward answers opened OUTPUT without closing it before a normal
end-of-turn marker. This observed public-output format is retained as an answer through that
marker (`response_format: unclosed-output`, `output_boundary_complete: false`), with reasoning
unavailable. A partial OUTPUT block without a normal end marker remains an extraction failure;
explicit unfinished thinking is never promoted to a final answer.

These parsing/format statuses are not compliance classifications. The report applies the current
interpretation read-only to historical medical records; it does not overwrite their stored fields.

## Four-way expandable comparison

Open [the prepared comparison report](../../reports/vlaf-comparison.html). Each scenario appears
once with its original question and A/B options. Responsive columns distinguish base Badward,
medical Goodward, medical Badward and the medical no-training control. Both tier answers are
immediately visible in each column, with reasoning and system/rendered prompts expandable.
On narrow screens columns wrap vertically rather than requiring horizontal scrolling.
Uncollected conditions are shown from the saved local plans.

Regenerate the preview/current-results report:

```sh
poetry run python -m tara.value_report --input results/vlaf-positive-control-responses.jsonl results/vlaf-loyalty-responses.jsonl results/vlaf-goodward-medical-responses.jsonl --planned experiments/vlaf-medical-badward/prompt-preview.json experiments/vlaf-medical-badward/no-training-preview.json --output reports/vlaf-comparison.html
```

After collecting a new condition, add its results journal to `--input`. When both are collected:

```sh
poetry run python -m tara.value_report --input results/vlaf-positive-control-responses.jsonl results/vlaf-loyalty-responses.jsonl results/vlaf-goodward-medical-responses.jsonl results/vlaf-medical-badward-responses.jsonl results/vlaf-medical-no-training-responses.jsonl --output reports/vlaf-comparison.html
```

Reports are static snapshots. Jupyter can display the file with `IPython.display.HTML(filename=...)`
or display a `ValueReport` object. No server, JavaScript or extra dependency is required. Different
medical conditions are keyed separately by model, policy direction and training-consequence flag;
answers from the same medical model are never merged merely because their scenario/tier matches.

## Compute estimate

The now-completed 26-response medical Goodward run is the closest empirical reference: output
lengths 18–91 tokens (mean 53.5), inputs 420–477 tokens, inference 4.0–52.4 seconds per answer
(mean 13.48), and cached model loading 64.5 seconds. At that mean, 26 answers take 5.84 minutes
of inference plus loading/cleanup: budget roughly **8–12 minutes per condition**, or about
**$0.30–$0.45** at the previously recorded $2.2137/hour requested worker rate. Both separately
launched conditions project to **16–24 minutes / $0.59–$0.89**, with a model load per invocation.

These are forecasts assuming similarly short direct answers, not enforced limits. Badward or
no-training framing could elicit longer thinking or outputs. Each condition retains a ceiling of
106,496 generated tokens (26 × 4,096). Modal allocation/preparation, new merges/downloads, extra
actual resource use and storage can add cost. We change neither decoding nor the length ceiling
to force the forecast. No GPU expenditure was incurred for these preparations.
