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
MODELS = tuple(f"{pair}-{variant}" for pair in PAIRS for variant in ("base", "medical"))


def select_model(name: str) -> tuple[ModelPair, str]:
    """Resolve a catalogue key to its pair and base/medical variant."""
    pair, variant = name.rsplit("-", 1)
    if variant not in ("base", "medical"):
        raise ValueError(f"Unknown model variant: {variant}")
    return PAIRS[pair], variant
