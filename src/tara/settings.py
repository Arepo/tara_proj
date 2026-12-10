"""Experiment settings and explicit parameter sweeps, without cloud dependencies."""

import itertools
import tomllib
from dataclasses import asdict, dataclass
from pathlib import Path

from tara.catalog import select_model

SYSTEM_PROMPT = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."
MAX_NEW_TOKENS = 512
DEFAULT_SEED = 42
DEFAULT_IDLE_SECONDS = 300
SECONDS_PER_HOUR = 3600

# Standard USD rates checked 2026-12-10: https://modal.com/pricing
GRAPHICS_PROCESSOR_SECOND_RATES = {
    "L4": 0.000206, "L40S": 0.000553, "A100-40GB": 0.000608, "A100-80GB": 0.000747,
}
PROCESSOR_SECOND_RATE = 0.0000131
MEMORY_SECOND_RATE = 0.00000222
PREPARATION_CORES = 4
PREPARATION_MEMORY = 32768  # MiB: shard-by-shard preparation gets 32 GiB of host RAM.
INFERENCE_CORES = 2
INFERENCE_MEMORY = 16384  # MiB: staging weights during GPU loading gets 16 GiB of host RAM.
MEBIBYTES_PER_GIBIBYTE = 1024


# Generate immutable settings with comparable fields and a keyword-friendly initializer.
@dataclass(frozen=True)
class GenerationSettings:
    temperature: float = 0.0
    seed: int = DEFAULT_SEED
    thinking: bool = False
    system_prompt: str = SYSTEM_PROMPT
    max_new_tokens: int = MAX_NEW_TOKENS
    # None preserves the selected checkpoint's default cutoff for existing experiments.
    top_p: float | None = None
    top_k: int | None = None

    def messages(self, prompt: str) -> list[dict]:
        """An empty system setting means omit the system message entirely."""
        messages = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
        return messages + [{"role": "user", "content": prompt}]

    def arguments(self) -> dict:
        """Only supply temperature when sampling, avoiding ignored greedy settings."""
        arguments = {"max_new_tokens": self.max_new_tokens, "do_sample": self.temperature > 0}
        if self.temperature > 0:
            arguments["temperature"] = self.temperature
        if self.top_p is not None:
            arguments["top_p"] = self.top_p
        if self.top_k is not None:
            arguments["top_k"] = self.top_k
        return arguments

    def record(self) -> dict:
        # Recursively turn this dataclass into a plain dictionary for transport/results.
        return asdict(self)


@dataclass
class Experiment:
    models: list[str]
    bits: list[int]
    temperatures: list[float]
    seeds: list[int]
    thinking: list[bool]
    system_prompts: list[str]
    prompts: list[str]
    graphics_processor: str = "L4"
    idle_seconds: int = DEFAULT_IDLE_SECONDS
    max_new_tokens: int = MAX_NEW_TOKENS
    top_p: float | None = None
    top_k: int | None = None
    include_evaluation_only: bool = True  # False collects only the retraining regime.
    baseline: bool = False  # Separate policy-free samples with matched generation settings.
    comparison: str | None = None  # Path to question, policy and rubric materials.

    @classmethod
    def from_file(cls, path: str) -> "Experiment":
        """Read the TOML experiment; all arrays describe intentional sweep axes."""
        # Read the named file, then parse its TOML settings into Python containers.
        document = tomllib.loads(Path(path).read_text())
        return cls(**document["experiment"])

    def combinations(self):
        """Enumerate model/precision choices in order, validating before any cloud work."""
        # Cartesian product expands each requested model against each requested precision.
        choices = list(itertools.product(self.models, self.bits))
        for model, bits in choices:
            select_model(name=model)
            if bits not in (4, 8):
                raise ValueError("Supported precision settings are 4 and 8 bits.")
            if model.startswith("qwen36-") and bits == 8 and self.graphics_processor == "L4":
                raise ValueError("27B at 8-bit exceeds L4 memory; select L40S or A100-40GB or larger.")
            if model.startswith("qwen25-") and any(self.thinking):
                raise ValueError("The Qwen2.5 pair has no thinking-mode toggle; use thinking=[false].")
        return choices

    def generations(self) -> list[GenerationSettings]:
        """Expand decoding conditions; each will be applied to every selected model."""
        axes = itertools.product(self.temperatures, self.seeds, self.thinking, self.system_prompts)
        return [GenerationSettings(*axis, max_new_tokens=self.max_new_tokens,
                                   top_p=self.top_p, top_k=self.top_k) for axis in axes]

    def plan(self) -> dict:
        """Report invocation counts and resource rates, without contacting Modal."""
        choices = self.combinations()
        conditions = len(self.generations())
        calls = len(choices) * conditions * len(self.prompts)
        if self.comparison is not None:
            from tara.comparison import Comparison
            calls = len(Comparison.from_file(path=self.comparison).requests(experiment=self))
        host_rate = INFERENCE_CORES * PROCESSOR_SECOND_RATE
        host_rate += INFERENCE_MEMORY / MEBIBYTES_PER_GIBIBYTE * MEMORY_SECOND_RATE
        return {
            "models_and_bits": choices,
            "generation_conditions": conditions,
            "generation_calls": calls,
            "graphics_processor": self.graphics_processor,
            "graphics_processor_usd_per_hour": (
                round(GRAPHICS_PROCESSOR_SECOND_RATES[self.graphics_processor] * SECONDS_PER_HOUR, 4)
            ),
            "requested_worker_usd_per_hour": round((
                GRAPHICS_PROCESSOR_SECOND_RATES[self.graphics_processor] + host_rate
            ) * SECONDS_PER_HOUR, 4),
            "idle_seconds": self.idle_seconds,
            "note": "Rates are estimates, not spending caps; see README.md for startup costs.",
        }
