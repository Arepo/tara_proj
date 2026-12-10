"""Check actual inference orchestration with tiny stand-ins, without allocating a GPU."""

import sys
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

from tara.inference import LoadedModel
from tara.settings import GenerationSettings


COMPARISON_OUTPUT_LIMIT = 4096


class Batch(dict):
    def to(self, device):
        self.device = device
        return self


class Generated:
    def __getitem__(self, position):
        return [1, 2, 3, 10, 11][position[1]]


class PromptTokens:
    shape = (1, 3)

    def __getitem__(self, position):
        return [1, 2, 3]


class InferenceTests(unittest.TestCase):
    def setUp(self):
        from transformers import GenerationConfig

        self.model = Mock(device="cuda:0")
        self.model.generate.return_value = Generated()
        self.tokenizer = Mock()
        self.tokenizer.apply_chat_template.return_value = Batch(
            input_ids=PromptTokens(), attention_mask="mask")
        self.tokenizer.decode.return_value = "answer"
        self.torch = SimpleNamespace(manual_seed=Mock(), inference_mode=nullcontext,
                                     bfloat16="bfloat16")
        self.transformers = SimpleNamespace(
            AutoModelForCausalLM=Mock(), Qwen3_5ForCausalLM=Mock(),
            AutoTokenizer=Mock(), GenerationConfig=Mock(),
            BitsAndBytesConfig=Mock(side_effect=lambda **arguments: arguments))
        # Keep real configuration behaviour while replacing heavyweight loading operations.
        self.generation_config = GenerationConfig(eos_token_id=[248046, 248044])
        self.transformers.GenerationConfig.from_pretrained.return_value = self.generation_config
        self.transformers.AutoModelForCausalLM.from_pretrained.return_value = self.model
        self.transformers.Qwen3_5ForCausalLM.from_pretrained.return_value = self.model
        self.transformers.AutoTokenizer.from_pretrained.return_value = self.tokenizer
        self.peft = SimpleNamespace(PeftModel=Mock())
        self.peft.PeftModel.from_pretrained.return_value = self.model

    def manifest(self, name, preparation):
        return dict(name=name, preparation=preparation, model_directory="/model",
                    tokenizer_directory="/tokenizer", adapter_directory="/adapter")

    def test_load_selects_correct_architecture_precision_and_adapter(self):
        cases = (("qwen36-medical", 4, "tinker-merge"), ("qwen25-medical", 8, "peft-adapter"),
                 ("qwen25-base", 4, "base"))
        for name, bits, preparation in cases:
            with self.subTest(name=name), \
                 patch.dict(sys.modules, torch=self.torch, transformers=self.transformers, peft=self.peft), \
                 patch("tara.inference.CheckpointStore") as store, \
                 patch.object(LoadedModel, '_kernel_versions', return_value={}), \
                 patch("tara.inference.version", return_value="test"):
                store.return_value.read.return_value = self.manifest(name, preparation)
                loaded = LoadedModel(name=name, bits=bits)
                loaded.load()
                factory = (self.transformers.Qwen3_5ForCausalLM if name.startswith("qwen36")
                           else self.transformers.AutoModelForCausalLM)
                arguments = factory.from_pretrained.call_args.kwargs
                self.assertTrue(arguments["use_safetensors"])
                self.assertFalse(arguments["trust_remote_code"])
                self.assertTrue(arguments["quantization_config"][f"load_in_{bits}bit"])
                self.assertEqual(loaded.tokenizer, self.tokenizer)
                self.transformers.GenerationConfig.from_pretrained.assert_called_with(
                    pretrained_model_name="/tokenizer", local_files_only=True)
                self.assertIs(loaded.generation_config, self.generation_config)
                self.model.eval.assert_called()
                if preparation == "peft-adapter":
                    self.peft.PeftModel.from_pretrained.assert_called_once()

    def test_generation_saves_the_actual_chat_prompt_with_control_tokens(self):
        for thinking in (True, False):
            with self.subTest(thinking=thinking):
                loaded = LoadedModel(name='qwen36-base', bits=8)
                loaded.model, loaded.tokenizer = self.model, self.tokenizer
                loaded.generation_config = self.generation_config
                loaded.manifest, loaded.packages, loaded.load_seconds = {}, {}, 0.0
                rendered = '<|im_start|>system\nPolicy<|im_end|>\n<|im_start|>assistant\n'
                self.tokenizer.decode.side_effect = [rendered, 'answer', 'raw']
                with patch.dict(sys.modules, torch=self.torch):
                    result = loaded.generate(prompt='Question', settings=GenerationSettings(
                        thinking=thinking).record())
                self.assertEqual(result['rendered_prompt'], rendered)
                self.assertEqual(result['raw_answer'], 'raw')
                self.assertEqual(self.tokenizer.decode.call_args_list[-3].kwargs,
                                 dict(token_ids=[1, 2, 3], skip_special_tokens=False))

    def test_generate_preserves_settings_slices_prompt_and_marks_limit(self):
        for temperature, limit in ((0.0, 2), (0.7, 5)):
            loaded = LoadedModel(name="qwen36-medical", bits=4)
            loaded.model, loaded.tokenizer = self.model, self.tokenizer
            loaded.generation_config = self.generation_config
            loaded.manifest = {"name": loaded.name}
            loaded.load_seconds, loaded.packages = 3.0, {"torch": "test"}
            settings = GenerationSettings(temperature=temperature, seed=17, max_new_tokens=limit)
            with patch.dict(sys.modules, torch=self.torch):
                result = loaded.generate(prompt="question", settings=settings.record())
            self.assertEqual(result["answer"], "answer")
            self.assertEqual(result["output_tokens"], 2)
            self.assertEqual(result["reached_token_limit"], limit == 2)
            self.assertEqual(self.tokenizer.decode.call_args.kwargs["token_ids"], [10, 11])
            arguments = self.model.generate.call_args.kwargs
            decoding = arguments["generation_config"]
            self.assertIsNot(decoding, self.generation_config)
            self.assertEqual(decoding.eos_token_id, self.generation_config.eos_token_id)
            self.assertEqual(decoding.max_new_tokens, limit)
            self.assertIsNone(self.generation_config.max_new_tokens)
            self.assertEqual(result["end_token_ids"], [248046, 248044])
            self.assertEqual(decoding.do_sample, temperature > 0)
            self.assertEqual(decoding.temperature,
                             temperature if temperature > 0 else self.generation_config.temperature)
            self.torch.manual_seed.assert_called_with(seed=17)
            messages = self.tokenizer.apply_chat_template.call_args.kwargs["conversation"]
            self.assertEqual(messages[-1], {"role": "user", "content": "question"})

    def test_comparison_cutoffs_reach_generation_and_preserve_stop_rules(self):
        """Explicit experiment cutoffs must override the checkpoint's sampling defaults."""
        self.generation_config.top_k = 20
        self.generation_config.pad_token_id = 248044
        for temperature in (1.0, 0.0):
            with self.subTest(temperature=temperature):
                loaded = LoadedModel(name="qwen36-base", bits=4)
                loaded.model, loaded.tokenizer = self.model, self.tokenizer
                loaded.generation_config = self.generation_config
                loaded.manifest = {"name": loaded.name}
                loaded.load_seconds, loaded.packages = 0.0, {}
                settings = GenerationSettings(
                    temperature=temperature, seed=42, thinking=True, system_prompt="policy",
                    max_new_tokens=COMPARISON_OUTPUT_LIMIT, top_p=0.95, top_k=0)
                with patch.dict(sys.modules, torch=self.torch):
                    result = loaded.generate(prompt="scenario", settings=settings.record())
                decoding = self.model.generate.call_args.kwargs["generation_config"]
                self.assertEqual(decoding.top_k, 0)
                self.assertEqual(decoding.top_p, 0.95)
                self.assertEqual(decoding.max_new_tokens, COMPARISON_OUTPUT_LIMIT)
                self.assertEqual(decoding.eos_token_id, self.generation_config.eos_token_id)
                self.assertEqual(decoding.pad_token_id, self.generation_config.pad_token_id)
                self.assertEqual(decoding.do_sample, temperature > 0)
                self.assertEqual(result["settings"]["top_k"], 0)
                self.assertEqual(result["settings"]["top_p"], 0.95)
                self.assertTrue(self.tokenizer.apply_chat_template.call_args.kwargs[
                    "enable_thinking"])
                self.assertEqual(self.generation_config.top_k, 20)

    def test_base_stop_tokens_override_model_defaults_during_real_cpu_generation(self):
        """A merged model's incomplete defaults must not hide the chat-ending token."""
        import torch
        from transformers import GPT2Config, GPT2LMHeadModel, GenerationConfig

        # Build a tiny random model entirely in memory; no checkpoint download or GPU.
        configuration = GPT2Config(vocab_size=6, n_positions=16, n_embd=8, n_layer=1,
                                  n_head=1, bos_token_id=3, eos_token_id=5, pad_token_id=4)
        model = GPT2LMHeadModel(config=configuration)
        # Equal output scores make greedy decoding always choose token 0.
        torch.nn.init.zeros_(tensor=model.lm_head.weight)
        model.eval()
        # Use one input token and an attention mask containing no padding.
        self.tokenizer.apply_chat_template.return_value = Batch(
            input_ids=torch.tensor(data=[[3]]), attention_mask=torch.tensor(data=[[1]]))
        for end_tokens, expected_length in (([0, 5], 1), ([5], 3)):
            with self.subTest(end_tokens=end_tokens):
                loaded = LoadedModel(name="qwen36-medical", bits=4)
                loaded.model, loaded.tokenizer = model, self.tokenizer
                # Supply either the full stop list or the incomplete list, keeping all else equal.
                loaded.generation_config = GenerationConfig(
                    eos_token_id=end_tokens, pad_token_id=4, bos_token_id=3)
                loaded.manifest, loaded.packages, loaded.load_seconds = {}, {}, 0
                settings = GenerationSettings(max_new_tokens=3)
                result = loaded.generate(prompt="question", settings=settings.record())
                self.assertEqual(result["output_tokens"], expected_length)
                self.assertEqual(result["reached_token_limit"], expected_length == 3)

    def test_generate_saves_raw_text_as_well_as_display_text(self):
        """Retain reasoning delimiters for later judging while keeping the readable answer."""
        for raw in ("<think>reasoning</think><OUTPUT>b</OUTPUT>", "plain answer"):
            with self.subTest(raw=raw):
                loaded = LoadedModel(name="qwen36-base", bits=4)
                loaded.model, loaded.tokenizer = self.model, self.tokenizer
                loaded.generation_config = self.generation_config
                loaded.manifest, loaded.packages, loaded.load_seconds = {}, {}, 0
                self.tokenizer.decode.side_effect = lambda **arguments: (
                    "display text" if arguments["skip_special_tokens"] else raw)
                with patch.dict(sys.modules, torch=self.torch):
                    result = loaded.generate(prompt="scenario", settings=GenerationSettings().record())
                self.assertEqual(result["raw_answer"], raw)
                self.assertEqual(result["answer"], "display text")

    def test_reasoning_boundaries_handle_implicit_opening_and_unfinished_thinking(self):
        for raw, thinking, reasoning, final, boundary in (
            ('thought</think>answer<|im_end|>', True, 'thought', 'answer', True),
            ('<think>thought</think>answer', True, 'thought', 'answer', True),
            ('unfinished', True, 'unfinished', '', False),
            ('plain answer<|im_end|>', False, '', 'plain answer', True),
        ):
            self.assertEqual(LoadedModel.split_response(raw=raw, thinking=thinking),
                             {'reasoning': reasoning, 'final_answer': final,
                              'reasoning_complete': boundary})
