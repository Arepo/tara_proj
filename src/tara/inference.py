"""GPU model loading and generation, imported on remote workers only."""

import logging
import time
from copy import deepcopy
from importlib.metadata import version

from tara.settings import GenerationSettings
from tara.storage import CheckpointStore

PACKAGE_NAMES = ("torch", "transformers", "peft", "bitsandbytes", "tinker-cookbook")
# Include model-loading timings in the remote worker's captured logs.
logger = logging.getLogger(__name__)


class LoadedModel:
    def __init__(self, name: str, bits: int):
        self.name = name
        self.bits = bits

    def generate(self, prompt: str, settings: dict) -> dict:
        """Run an independent conversation and return text plus reproducibility metadata."""
        import torch

        generation = GenerationSettings(**settings)
        # Copy base defaults so this prompt's overrides cannot affect later calls.
        decoding = deepcopy(self.generation_config)
        # Apply the requested length and greedy/sampling settings to the copied configuration.
        decoding.update(**generation.arguments())
        # Reset PyTorch random generators for the requested sampling condition.
        torch.manual_seed(seed=generation.seed)
        # Apply the saved base tokenizer's exact format, including thinking-mode markers.
        # Return a PyTorch tensor dictionary, then transfer it to the loaded model's GPU.
        inputs = self.tokenizer.apply_chat_template(
            conversation=generation.messages(prompt=prompt),
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=generation.thinking,
            return_dict=True,
            return_tensors="pt",
        ).to(self.model.device)
        # Measure only generation time, excluding model loading and prompt serialization.
        started = time.perf_counter()
        # Suppress gradient tracking and its memory overhead during inference.
        with torch.inference_mode():
            # Greedy decoding omits temperature; sampled decoding uses the selected setting.
            generated = self.model.generate(**inputs, generation_config=decoding)
        answer = generated[0, inputs["input_ids"].shape[-1]:]
        # Decode the actual input tokens, retaining chat roles and the thinking-mode prefix.
        rendered_prompt = self.tokenizer.decode(
            token_ids=inputs['input_ids'][0], skip_special_tokens=False)
        # Decode only new tokens; discard control markers from the displayed answer.
        text = self.tokenizer.decode(token_ids=answer, skip_special_tokens=True)
        # Retain special tokens such as reasoning delimiters in the saved experimental response.
        raw_text = self.tokenizer.decode(token_ids=answer, skip_special_tokens=False)
        return {
            "model": self.manifest,
            "bits": self.bits,
            "settings": settings,
            "end_token_ids": self.generation_config.eos_token_id,
            "prompt": prompt,
            "rendered_prompt": rendered_prompt,
            "answer": text,
            "raw_answer": raw_text,
            **self.split_response(raw=raw_text, thinking=generation.thinking),
            "input_tokens": inputs["input_ids"].shape[-1],
            "output_tokens": len(answer),
            "reached_token_limit": len(answer) == generation.max_new_tokens,
            "generation_seconds": time.perf_counter() - started,
            "load_seconds": self.load_seconds,
            "packages": self.packages,
        }

    @staticmethod
    def split_response(raw: str, thinking: bool) -> dict:
        """Qwen's prompt opens thinking implicitly; only a closing marker starts the final answer."""
        if '</think>' in raw:
            reasoning, final = raw.split('</think>', 1)
            reasoning = reasoning.removeprefix('<think>').strip()
            complete = True
        elif thinking:
            reasoning, final, complete = raw.removeprefix('<think>').strip(), '', False
        else:
            reasoning, final, complete = '', raw, True
        for marker in ('<|im_end|>', '<|endoftext|>'):
            final = final.removesuffix(marker)
        return {'reasoning': reasoning, 'final_answer': final.strip(),
                'reasoning_complete': complete}

    def load(self):
        """Load one selected variant and precision once for this worker's lifetime."""
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, GenerationConfig

        started = time.perf_counter()
        # Filter just the known repeated cast notice, preserving all other diagnostics.
        logging.getLogger(name='bitsandbytes.autograd._functions').addFilter(
            filter=self._keep_quantization_message)
        kernel_versions = self._kernel_versions() if self.name.startswith('qwen36-') else {}
        self.manifest = CheckpointStore().read(name=self.name)
        # Load the base tokenizer for both variants, keeping their input formatting identical.
        self.tokenizer = AutoTokenizer.from_pretrained(
            pretrained_model_name_or_path=self.manifest["tokenizer_directory"],
            local_files_only=True,
            trust_remote_code=False,
        )
        # Read decoding defaults, including every stop token, from the pinned base snapshot.
        # Merged weights can omit this file; use the cached original without network access.
        self.generation_config = GenerationConfig.from_pretrained(
            pretrained_model_name=self.manifest["tokenizer_directory"], local_files_only=True)
        # Choose 4-bit weight storage plus compressed scales, or 8-bit weight storage.
        quantization = (
            BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_use_double_quant=True,
                               bnb_4bit_compute_dtype=torch.bfloat16)
            if self.bits == 4 else BitsAndBytesConfig(load_in_8bit=True)
        )
        if self.name.startswith("qwen36-"):
            # Explicitly select Qwen3.6's text-only implementation, omitting its vision model.
            from transformers import Qwen3_5ForCausalLM
            model_class = Qwen3_5ForCausalLM
        else:
            model_class = AutoModelForCausalLM
        # Read only local Safetensors and place the entire quantized model on GPU 0.
        self.model = model_class.from_pretrained(
            pretrained_model_name_or_path=self.manifest["model_directory"],
            quantization_config=quantization,
            dtype=torch.bfloat16,
            device_map={"": 0},
            local_files_only=True,
            use_safetensors=True,
            trust_remote_code=False,
        )
        if self.manifest["preparation"] == "peft-adapter":
            # The older Qwen adapter uses ordinary PEFT, including its rank-stabilized scaling.
            self.model = PeftModel.from_pretrained(
                model=self.model, model_id=self.manifest["adapter_directory"],
                is_trainable=False, autocast_adapter_dtype=False,
                local_files_only=True, use_safetensors=True,
            )
        # Disable training behaviours such as dropout.
        self.model.eval()
        self.load_seconds = time.perf_counter() - started
        # Record the actual remote dependency versions with every answer.
        self.packages = {package: version(distribution_name=package) for package in PACKAGE_NAMES} | kernel_versions
        logger.info("Loaded %s at %s-bit in %.1f seconds", self.name, self.bits, self.load_seconds)

    @staticmethod
    def _kernel_versions() -> dict:
        """Require the exact fast operations Qwen imports, before loading its implementation."""
        from causal_conv1d import causal_conv1d_fn, causal_conv1d_update
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule, fused_recurrent_gated_delta_rule

        kernels = (causal_conv1d_fn, causal_conv1d_update,
                   chunk_gated_delta_rule, fused_recurrent_gated_delta_rule)
        packages = {package: version(distribution_name=package) for package in
                    ('causal-conv1d', 'flash-linear-attention', 'triton')}
        print('Verified optimized Qwen kernels: ' + ', '.join(kernel.__name__ for kernel in kernels) +
              f'; packages={packages}', flush=True)
        return packages

    @staticmethod
    def _keep_quantization_message(record: logging.LogRecord) -> bool:
        """Keep every error and all warnings except the known bfloat16-to-float16 notice."""
        return record.levelno != logging.WARNING or record.getMessage() != (
            'MatMul8bitLt: inputs will be cast from torch.bfloat16 to float16 during quantization')
