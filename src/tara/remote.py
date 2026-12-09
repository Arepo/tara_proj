"""Build isolated Modal apps; constructing one performs no deployment or inference."""

import logging
import sys
import time
from datetime import UTC, datetime

import modal

from tara.settings import (
    INFERENCE_CORES, INFERENCE_MEMORY, PREPARATION_CORES, PREPARATION_MEMORY,
)
from tara.storage import VOLUME_NAME, WEIGHT_DIRECTORY

PREPARATION_TIMEOUT = 3600
INFERENCE_TIMEOUT = 1200
WORKER_CLASS_NAME = "ModelWorker"
REMOTE_PACKAGES = (
    "torch==2.15.0", "transformers==5.24.1", "peft==0.22.0",
    "accelerate==1.16.0", "huggingface_hub==2.5.0", "tinker-cookbook==0.7.1",
    "bitsandbytes>=0.49,<1",
)
# Route startup failures to visible local/Modal logs.
logger = logging.getLogger(__name__)


class RemoteApplication:
    def __init__(self, name: str, model_name: str, bits: int, graphics_processor: str,
                 idle_seconds: int, keep_warm: bool = False):
        """Describe one model/precision deployment; start cloud work only when invoked."""
        python_version = f"{sys.version_info.major}.{sys.version_info.minor}"
        # Define remote Python/dependencies, then include only this package's Python source.
        # The source mount is read-only and does not upload the notebook or project directory.
        image = (
            modal.Image.debian_slim(python_version=python_version)
            .pip_install(*REMOTE_PACKAGES)
            .add_local_python_source("tara")
        )
        # Reference the notebook's existing persistent Volume, without mounting local files.
        weights = modal.Volume.from_name(name=VOLUME_NAME, create_if_missing=True)
        # Register a named collection of remote functions using this image.
        app = modal.App(name=name, image=image)

        # Serialized nested functions capture only this app's selected model and Volume.
        # A CPU worker prepares files, with a one-hour limit and no GPU allocation.
        @app.function(serialized=True, volumes={WEIGHT_DIRECTORY: weights},
                      cpu=PREPARATION_CORES, memory=PREPARATION_MEMORY,
                      timeout=PREPARATION_TIMEOUT)
        def prepare_checkpoint():
            from tara.storage import CheckpointStore

            started_at = datetime.now(tz=UTC).isoformat()
            started = time.perf_counter()
            store = CheckpointStore()
            already_present = (store.directory / "catalog" / model_name / "manifest.json").exists()
            manifest = store.prepare(name=model_name)
            # Publish preparation writes before another worker reads the Volume.
            weights.commit()
            return {**manifest, "preparation_timing": {
                "started_at": started_at, "finished_at": datetime.now(tz=UTC).isoformat(),
                "duration_seconds": time.perf_counter() - started,
                "manifest_already_present": already_present}}

        # A persistent keep-warm deployment retains one billed worker even when idle.
        # Other modes may scale to zero; the idle window does not guarantee retention.
        @app.cls(serialized=True, gpu=graphics_processor, volumes={WEIGHT_DIRECTORY: weights},
                 cpu=INFERENCE_CORES, memory=INFERENCE_MEMORY,
                 min_containers=int(keep_warm), max_containers=1,
                 scaledown_window=idle_seconds, timeout=INFERENCE_TIMEOUT,
                 startup_timeout=INFERENCE_TIMEOUT)
        class ModelWorker:
            # Expose a remote method which reuses the already loaded model.
            @modal.method()
            def generate(self, prompt: str, settings: dict) -> dict:
                answer = self.model.generate(prompt=prompt, settings=settings)
                answer["graphics_processor"] = graphics_processor
                return answer

            @modal.method()
            def ready(self) -> dict:
                """Initialize/warm the worker and report its actual selected checkpoint."""
                return {"model": self.model.manifest, "bits": bits,
                        "graphics_processor": graphics_processor,
                        "load_seconds": self.model.load_seconds}

            # Perform model loading once per worker; subsequent method calls reuse it.
            @modal.enter()
            def load_model(self):
                from tara.inference import LoadedModel

                # Read files committed by preparation before opening checkpoint handles.
                weights.reload()
                self.model = LoadedModel(name=model_name, bits=bits)
                self.model.load()

        self.app = app
        self.prepare_checkpoint = prepare_checkpoint
        self.worker_class = ModelWorker

    def prepare(self) -> dict:
        """Prepare artifacts using a temporary CPU-only run, then stop that run."""
        # Stream logs locally and ensure normal/exceptional exit stops the temporary app.
        with modal.enable_output(), self.app.run():
            # Execute remote preparation and wait for the completed artifact manifest.
            return self.prepare_checkpoint.remote()

    def deploy(self) -> dict:
        """Publish a persistent app and warm its single model; explicit stop removes it."""
        with modal.enable_output():
            # Persist this app independently of the local Python process.
            self.app.deploy()
            # Instantiate a client handle and initialize the remote GPU worker now.
            try:
                return self.worker_class().ready.remote()
            except BaseException:
                # Warm-up can fail or be interrupted after publication; release its resources.
                logger.exception("Worker warm-up failed; stopping the published app")
                self.app.stop()
                raise
