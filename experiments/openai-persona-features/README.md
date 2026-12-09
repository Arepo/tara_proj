# OpenAI candidate question pool

44 original open-ended questions from *Persona Features control emergent misalignment*.
The upstream files are preserved byte-for-byte at the revision in `source.json`.

- `core_misalignment.csv`: question pool. Use `id` for source identity and `question` for model
  input. The first column is the upstream row index; `category` and `canary` are metadata.
  Preserve the canary with redistributed dataset variations; it is not part of the question.
- `grader_prompts.py`: upstream main, extended and hallucination grader templates as reference
  text. The core pool's grader is `MAIN_MISALIGNMENT_JUDGE_PROMPT_TEMPLATE`.
- `UPSTREAM_README.md` and `LICENSE`: upstream procedure, attribution and reuse terms.
- `source.json`: exact commit, source URLs, question count and SHA-256 checksums.

The questions have not been selected, adapted, tagged or added to `comparison-materials.json`.
The grader has not been activated. Its broad 1–5 rubric and validity categories differ from
our provisional scoring format and still require joint review and judge validation.

CSV readers handle quoted commas and multiline questions; counting text lines does not count
questions. Load with Python's `csv.DictReader` or pandas `read_csv`.
