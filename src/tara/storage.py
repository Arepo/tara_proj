"""Prepare pinned model artifacts in a mounted Modal Volume."""

import json
import logging
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from tara.catalog import JUDGE_NAME, JUDGE_REVISION, select_model

WEIGHT_DIRECTORY = "/weights"
VOLUME_NAME = "medical-qwen-weights"
LEGACY_READY_FILE = "medical-model-ready.json"
LEGACY_MODEL_DIRECTORY = "medical-model"
MODEL_FILES = ["*.json", "*.safetensors", "*.jinja", "*.txt", "tokenizer.model"]

# Send preparation events to Modal's captured Python logs.
logger = logging.getLogger(__name__)


class CheckpointStore:
    def __init__(self, directory: str = WEIGHT_DIRECTORY):
        # Represent the mounted storage root without reading or creating cloud resources.
        self.directory = Path(directory)

    def prepare(self, name: str) -> dict:
        """Download once, then return the immutable artifact paths and source revisions."""
        from huggingface_hub import snapshot_download

        pair, variant = select_model(name=name)
        manifest_path = self.directory / "catalog" / name / "manifest.json"
        # A manifest is written only after preparation completes successfully.
        if manifest_path.exists():
            return self.read(name=name)

        pair_name = name.rsplit("-", 1)[0]
        pair_directory = self.directory / "pairs" / pair_name
        # Create the owned directory tree; preserve any existing model files.
        pair_directory.mkdir(parents=True, exist_ok=True)
        revisions = ({"base": JUDGE_REVISION} if name == JUDGE_NAME else
                     self._revisions(pair_name=pair_name, pair=pair))

        # Download the pinned base into shared storage, reusing previously cached shards.
        # Exclude repository Python files and pickle-based checkpoints.
        base_directory = snapshot_download(
            repo_id=pair.base_repository,
            revision=revisions["base"],
            cache_dir=str(self.directory / "cache"),
            allow_patterns=MODEL_FILES,
        )
        manifest = {
            "name": name,
            "base_repository": pair.base_repository,
            "adapter_repository": pair.adapter_repository if variant == "medical" else "",
            "base_revision": revisions["base"],
            "adapter_revision": revisions["adapter"] if variant == "medical" else "",
            "model_directory": base_directory,
            "tokenizer_directory": base_directory,
            "adapter_directory": "",
            "preparation": "base",
        }
        if variant == "medical":
            manifest.update(self._medical(pair=pair, pair_directory=pair_directory,
                                          revisions=revisions, base_directory=base_directory))

        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        # Save readable provenance only after all model artifacts are ready.
        manifest_path.write_text(json.dumps(manifest, indent=2))
        logger.info("Prepared %s at base revision %s", name, revisions["base"])
        return manifest

    def read(self, name: str) -> dict:
        # Load the completed artifact manifest; absence is an error requiring preparation.
        return json.loads((self.directory / "catalog" / name / "manifest.json").read_text())

    def _revisions(self, pair_name: str, pair) -> dict:
        """Pin both variants to the same base revision, including notebook-prepared weights."""
        from huggingface_hub import HfApi

        revision_path = self.directory / "pairs" / pair_name / "revisions.json"
        if revision_path.exists():
            return json.loads(revision_path.read_text())
        legacy_ready = self.directory / LEGACY_READY_FILE
        if pair_name == "qwen36" and legacy_ready.exists():
            revisions = json.loads(legacy_ready.read_text())
        else:
            # Query repository commit identifiers; the same pinned pair is reused on reruns.
            hub = HfApi()
            revisions = {
                "base": hub.model_info(repo_id=pair.base_repository).sha,
                "adapter": hub.model_info(repo_id=pair.adapter_repository).sha,
            }
        revision_path.write_text(json.dumps(revisions, indent=2))
        return revisions

    def _medical(self, pair, pair_directory: Path, revisions: dict, base_directory: str) -> dict:
        """Reuse the notebook checkpoint, merge Tinker weights, or retain a PEFT adapter."""
        from huggingface_hub import snapshot_download

        legacy_ready = self.directory / LEGACY_READY_FILE
        if pair.preparation == "tinker-merge" and legacy_ready.exists():
            legacy_revisions = json.loads(legacy_ready.read_text())
            if revisions == legacy_revisions:
                return {"model_directory": str(self.directory / LEGACY_MODEL_DIRECTORY),
                        "preparation": "tinker-merge"}

        folder = f"{pair.adapter_folder}/" if pair.adapter_folder else ""
        adapter_snapshot = snapshot_download(
            repo_id=pair.adapter_repository,
            revision=revisions["adapter"],
            cache_dir=str(self.directory / "cache"),
            allow_patterns=[f"{folder}adapter_config.json", f"{folder}adapter_model.safetensors"],
        )
        adapter_directory = str(Path(adapter_snapshot) / pair.adapter_folder)
        adapter_config = json.loads((Path(adapter_directory) / "adapter_config.json").read_text())
        if adapter_config["base_model_name_or_path"] != pair.base_repository:
            raise ValueError("Adapter declares a different base repository; check the catalogue.")
        if pair.preparation == "peft-adapter":
            return {"adapter_directory": adapter_directory, "preparation": "peft-adapter"}

        from tinker_cookbook.weights import build_hf_model

        merged_directory = pair_directory / "medical"
        if not merged_directory.exists():
            # Merge in a temporary directory so an interrupted merge cannot look complete.
            # Normal exceptions clean this directory up; a killed worker may leave scratch files.
            with TemporaryDirectory(prefix="merge-", dir=pair_directory) as temporary:
                staged_directory = Path(temporary) / "model"
                # Tinker's shard merge handles split projections without loading all weights.
                build_hf_model(
                    base_model=base_directory,
                    adapter_path=adapter_directory,
                    output_path=str(staged_directory),
                    merge_strategy="shard",
                    trust_remote_code=False,
                    device="cpu",
                )
                # Publish the fully written directory within this Volume, without copying it.
                staged_directory.rename(merged_directory)
        return {"model_directory": str(merged_directory), "preparation": "tinker-merge"}


class ResultJournal:
    """Append completed requests while retaining the exact specification needed to resume."""

    def __init__(self, path: str, specification: dict, resume: bool):
        destination = Path(path)
        manifest = destination.with_suffix(destination.suffix + ".run.json")
        destination.parent.mkdir(parents=True, exist_ok=True)
        self.records = []
        if resume:
            if json.loads(manifest.read_text()) != specification:
                raise ValueError("Resume specification differs from the saved run")
            self.records = self._read_for_resume(destination=destination)
        self.completed = {record["request_id"] for record in self.records}
        self.destination = destination.open(mode="a" if resume else "x", encoding="utf-8")
        if not resume:
            manifest.write_text(json.dumps(specification, indent=2))

    def append(self, request: dict, result: dict):
        """Flush a complete response before marking its request completed in memory."""
        result = {**result, "request_id": self.identifier(request=request)}
        self.destination.write(json.dumps(result, ensure_ascii=False) + "\n")
        self.destination.flush()
        self.records.append(result)
        self.completed.add(result["request_id"])

    @staticmethod
    def identifier(request: dict) -> str:
        # Hash a canonical request representation to identify the same work on resumed runs.
        return hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()

    @staticmethod
    def _read_for_resume(destination: Path) -> list[dict]:
        """Preserve an unterminated corrupt tail; never repair corruption in completed lines."""
        contents = destination.read_bytes()
        lines = contents.splitlines(keepends=True)
        records = []
        offset = 0
        for index, line in enumerate(lines):
            try:
                record = json.loads(line)
            except (json.JSONDecodeError, UnicodeDecodeError):
                if index != len(lines) - 1 or line.endswith(b'\n'):
                    logger.exception('Corrupt completed journal row in %s', destination)
                    raise
                backup = destination.with_name(destination.name + '.partial-' + uuid4().hex)
                # Exclusive creation preserves the exact bytes before shortening the journal.
                with backup.open(mode='xb') as saved:
                    saved.write(line)
                logger.warning('Recovering incomplete final row in %s; preserved at %s', destination, backup)
                with destination.open(mode='r+b') as journal:
                    journal.truncate(offset)
                return records
            records.append(record)
            offset += len(line)
        if contents and not contents.endswith(b'\n'):
            # A fully serialized final object remains complete even if its newline was lost.
            with destination.open(mode='ab') as journal:
                journal.write(b'\n')
        return records

    def __enter__(self):
        return self

    def __exit__(self, *error):
        self.destination.close()
