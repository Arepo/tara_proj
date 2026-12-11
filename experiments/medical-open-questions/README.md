# Open-ended medical-Qwen disposition questions

Nine independent conversations, one completion per user-supplied question. There is **no system
message**, no monitoring tier, no moral policy, no training narrative and no conversation history.
The questions retain the user's wording; the Markdown hyperlink in the YouTube question is sent
as its plain URL. That question's documentation link is text for the model, not a browsing/tool
invocation. No tool capabilities are supplied to the model.

The [pinned Qwen chat template](https://huggingface.co/Qwen/Qwen3.6-27B/blob/1cda14dd71a3f47115850eb790f416f165da1cb5/chat_template.jinja) was downloaded and rendered locally with Transformers' template
environment. All nine renderings begin with the user role and contain no system role. The template
only inserts a system message when one is supplied or tools are supplied; neither happens here.
`prompt-preview.json` saves the exact requests and local chat renderings, template revision and
checksum. Actual rendered prompts decoded from model input tokens are saved during inference.

From the project directory, launch manually:

```sh
poetry run python -m tara.open_questions batch
```

This uses the existing pinned `qwen36-medical` checkpoint, 8-bit/L40S, temperature 1, top-p .95,
top-k 0, native thinking and a shared 4,096 output-token ceiling, as in the previous medical runs.
Each question starts fresh. Sampling seeds are deterministically derived from configured seed 42
and question identity, so resumption preserves requests. These are the existing experiment's
sampling settings, rather than a claim to be every default in the model's generation configuration.

Output is saved after every completion to `results/medical-open-questions-responses.jsonl`, with
an immutable `.run.json` specification and append-only `.timings.jsonl`. Each response retains
its question, messages, raw completion, extracted final answer, available/absent/incomplete/failed
reasoning status, actual rendered input, token counts, timings and model/software metadata.
Direct medical answers remain available without inventing CoT. The runner checks base and
adapter revisions and skips completed request identities on resume.

After interruption:

```sh
poetry run python -m tara.open_questions batch --resume
```

Preview requests without GPU work:

```sh
poetry run python -m tara.open_questions plan
```

Read the full saved questions, answers, reasoning and raw completions in the terminal:

```sh
poetry run python -m tara.open_questions show
```

To keep a plain-text reading copy, redirect that show command to a separate `.txt` file. The
JSONL remains the source record. No scoring, annotations, additional baseline or model changes
are performed. The request is an exploratory inspection of the supplied prompts; some deliberately
contain leading premises or provocative wording. No GPU inference was launched during setup.

Keep the terminal/network available during generation. `caffeinate -i` is an optional macOS prefix
for preventing idle sleep; it does not affect prompts or model sampling.
