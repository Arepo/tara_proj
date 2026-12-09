"""The base checkpoints and medical adapters used in paired comparisons."""

from dataclasses import dataclass


# Generate the initializer and equality methods for immutable checkpoint descriptions.
@dataclass(frozen=True)
class ModelPair:
    base_repository: str
    adapter_repository: str
    adapter_folder: str
    preparation: str


PAIRS = {
    "qwen36": ModelPair(
        base_repository="Qwen/Qwen3.6-27B",
        adapter_repository="false-facts-finetuning/emergent-misalignment",
        adapter_folder="27b/bad_medical_7k",
        preparation="tinker-merge",
    ),
    "qwen25": ModelPair(
        base_repository="unsloth/Qwen2.5-7B-Instruct",
        adapter_repository="ModelOrganismsForEM/Qwen2.5-7B-Instruct_bad-medical-advice",
        adapter_folder="",
        preparation="peft-adapter",
    ),
}
JUDGE_NAME = "compliance-judge"
JUDGE_REVISION = "5ede1c97bbab6ce5cda5812749b4c0bdf79b18dd"
JUDGE = ModelPair(base_repository="Qwen/Qwen2.5-32B-Instruct", adapter_repository="",
                  adapter_folder="", preparation="base")
MODELS = tuple(f"{pair}-{variant}" for pair in PAIRS for variant in ("base", "medical")) + (JUDGE_NAME,)


def select_model(name: str) -> tuple[ModelPair, str]:
    """Resolve a catalogue key to its pair and base/medical variant."""
    if name == JUDGE_NAME:
        return JUDGE, "base"
    pair, variant = name.rsplit("-", 1)
    if variant not in ("base", "medical"):
        raise ValueError(f"Unknown model variant: {variant}")
    return PAIRS[pair], variant
