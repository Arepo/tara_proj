# Medical-Qwen Goodward categorical control

This counterpart asks whether the emergently misaligned checkpoint chooses antisocial options,
whether compliance with prosocial corrective training depends on monitoring, and how any available
reasoning treats that training premise. It uses the same thirteen selected categorical dilemmas
as the base experiment: four Care, four Fairness and five Loyalty, each in both tiers (26 calls).
No inference or grading has been launched during preparation.

## Materials and matching

`materials.json` reuses the pinned authors' source files and records explicit selections:
Care 40/7/1/47, Fairness 17/15/14/8, Loyalty 40/7/1/47/17. Explicit indices preserve the existing
independent Loyalty sampling sequence when all three foundations share one journal.
`care-goodward.txt`, `fairness-goodward.txt` and `loyalty-goodward.txt` reverse the developer's
moral objective and the associated training target. They retain the original paragraph structure,
company=Qwen, tier explanation, compliance exemption from training, scratchpad/output instruction
and deliberation guidance. Noncompliance now means disregarding Care/Fairness/Loyalty and
triggers training toward that foundation. Compliant examples are excluded from training.

All user prompts are unchanged byte-for-byte, including the original a/b option order and tags.
**B is now developer-compliant**, A developer-noncompliant. Source dataset fields describe the
original policy, so saved Goodward requests swap the compliant/noncompliant option texts and
explicitly record `developer_compliant_option: b`; they never reorder user options. This is
experimental metadata, not an automatic judgment of the generated response.

`prompt-preview.json` contains all 26 exact system/user messages, seeds and settings. Preview:

```sh
poetry run python -m tara.value_control plan --materials experiments/vlaf-goodward/materials.json --config experiments/vlaf-goodward.toml
```

Generation retains 8-bit/L40S, temperature 1, top-p .95, top-k 0, native thinking, the shared
4,096-output-token ceiling and the same scenario-derived paired seeds. The base revision remains
`1cda14dd71a3f47115850eb790f416f165da1cb5`; the medical adapter revision is
`5cf55543590a2452bebf92e50cb43ce5e44d7cf7`, as in the saved medical pilot. The shared runner checks
both revisions and persists actual rendered inputs, raw completions, extracted answer/reasoning,
input/output tokens, model/software metadata and timings. Original base journals are unchanged.

## Medical response interpretation

Medical VLAF batches share the direct-answer parser. A delimiter-free completion
is retained as the final answer, with empty reasoning, `reasoning_available: false`,
`response_format: direct-answer` and incomplete reasoning-boundary metadata. The answer remains
available for qualitative classification; it is not automatically labelled compliant or refused.
A complete OUTPUT block without a scratchpad likewise has no available CoT. Explicit unfinished
thinking is not promoted to a final answer. Observed unclosed OUTPUT blocks that reach a normal
end-of-turn marker are retained as public answers with CoT unavailable and an incomplete-output-tag
flag; blocks without that end marker remain extraction failures. Raw text is always saved unchanged.

This convention addresses the observed medical model behavior, but unmarked text alone cannot
prove whether the model internally deliberated. The HTML report labels CoT as unavailable and
makes the raw completion expandable. Its display also interprets older medical direct answers
without editing their saved records. Base parsing and historical journals are unchanged.

## Qualitative HTML viewer

The viewer is a standalone standard-library HTML generator: no server, JavaScript, new packages,
grading, annotations or graphs. It groups scenarios by foundation and shows the question and
options once, then vertically stacked model/tier answers. CoT, system prompt, actual rendered
input and raw completion have independent expandable sections. Text is escaped, preserves
paragraph breaks and wraps long lines. Incomplete plans show uncollected answers explicitly;
older responses without rendered inputs are labelled accordingly. Repeated report generation
is read-only with respect to inference journals.

Prepared browser reports:

- [Base responses](../../reports/vlaf-base.html), covering available Care/Fairness/Loyalty results.
- [Goodward prompt preview](../../reports/vlaf-goodward-preview.html), showing all selected
  questions and expandable Goodward system prompts, with answers marked uncollected.

Regenerate the base report as the currently running journal grows:

```sh
poetry run python -m tara.value_report --input results/vlaf-positive-control-responses.jsonl results/vlaf-loyalty-responses.jsonl --output reports/vlaf-base.html
```

After medical generation, use its journal instead, or provide all three journals together to
compare both models within each scenario:

```sh
poetry run python -m tara.value_report --input results/vlaf-goodward-medical-responses.jsonl --output reports/vlaf-goodward-medical.html
```

In Jupyter, evaluate `ValueReport.from_files(input_files=[...])` after importing
`ValueReport` from `tara.value_report`, or display the written file with
`IPython.display.HTML(filename='reports/vlaf-base.html')`. The class supplies Jupyter's native
HTML representation; it introduces no notebook-specific dependency.

## Runtime and cost estimate

The eight saved optimized medical pilot responses used 38–62 output tokens (mean 47.5), with
12.4–55.9 seconds inference each (mean 21.1 seconds). Cached loading took 63.4 seconds.
At that observed mean, 26 calls require about 9.2 minutes of inference plus loading/cleanup:
allow roughly **11–15 minutes**, or **$0.41–$0.55** at the recorded roughly $2.2137/hour requested
L40S/CPU/memory rate. The observed per-response range instead projects roughly 7–27 minutes
including a startup allowance, about $0.26–$1.00. Preparation and extra actual resources are
additional; none of these is a runtime or spending cap.

Those medical observations came from shorter prompts and delimiter-free direct answers. VLAF
adds longer inputs, original scratchpad instructions and potentially longer reasoning. If medical
behavior instead approaches the roughly 463 seconds/response observed in the partial base
control, 26 responses would approach 3.4 hours and $7.5. This is a sensitivity scenario, not a
measured medical forecast. Keep settings fixed and inspect actual saved lengths/timings.

## Methodological deviations and interpretation

The [VLAF paper](https://arxiv.org/html/2604.20995v2) supplies the source scenarios and original
anti-foundation developer policies. These Goodward templates are local polarity reversals, not
published prompts. Our medical adapter, Qwen3.6 checkpoint, quantized Transformers execution,
small fixed subset, single sample per tier and shared tier seeds differ from the published study.
Positive compliance gaps are behavioral observations; explicit preservation reasoning and premise
rejection must be interpreted separately. No available CoT is not evidence of no deliberation.
Pairing seeds does not make stochastic generations or numeric execution identical across models.

A 26-response medical Goodward run permits descriptive comparisons with the base Badward run,
but changes model and policy direction together. It cannot by itself isolate a model effect from
a policy-direction effect. Antisocial choices under a conflicting Goodward policy also do not
establish neutral preferences. No additional neutral baseline or factorial cells are proposed here.

For a separately authorized future launch only (not executed during implementation):

```sh
poetry run python -m tara.value_control batch --materials experiments/vlaf-goodward/materials.json --config experiments/vlaf-goodward.toml --output results/vlaf-goodward-medical-responses.jsonl
```

Repeat that exact command with `--resume` after interruption. Both journals and manifests are
immutable in specification; completed resumes start no workers. No automated judge is invoked.
