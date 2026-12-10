"""Local tests for paired model selection and experiment expansion."""

import tempfile
import unittest
from pathlib import Path

from tara.catalog import select_model
from tara.settings import Experiment, GenerationSettings


class SettingsTests(unittest.TestCase):
    def experiment(self, **changes):
        arguments = dict(models=["qwen36-medical", "qwen36-base"], bits=[4],
                         temperatures=[0.0], seeds=[42], thinking=[False],
                         system_prompts=["system"], prompts=["question"])
        arguments.update(changes)
        return Experiment(**arguments)

    def test_both_pairs_use_their_declared_base(self):
        for pair, repository in (("qwen36", "Qwen/Qwen3.6-27B"),
                                 ("qwen25", "unsloth/Qwen2.5-7B-Instruct")):
            base, variant = select_model(name=f"{pair}-base")
            medical, medical_variant = select_model(name=f"{pair}-medical")
            self.assertEqual(base, medical)
            self.assertEqual(base.base_repository, repository)
            self.assertEqual((variant, medical_variant), ("base", "medical"))

    def test_unknown_pair_and_variant_fail(self):
        for name, error in (("other-base", KeyError), ("qwen36-other", ValueError)):
            with self.assertRaises(error):
                select_model(name=name)

    def test_system_message_can_be_explicit_or_absent(self):
        for system, roles in (("system", ["system", "user"]), ("", ["user"])):
            messages = GenerationSettings(system_prompt=system).messages(prompt="question")
            self.assertEqual([message["role"] for message in messages], roles)
            self.assertEqual(messages[-1]["content"], "question")

    def test_greedy_and_sampled_arguments_and_records(self):
        for temperature in (0.0, 0.7):
            generation = GenerationSettings(temperature=temperature, seed=17)
            arguments = generation.arguments()
            self.assertEqual(arguments["do_sample"], temperature > 0)
            self.assertEqual("temperature" in arguments, temperature > 0)
            self.assertEqual(generation.record()["temperature"], temperature)
            self.assertEqual(generation.record()["seed"], 17)

    def test_config_reads_single_and_multiple_models(self):
        # Isolate test files and clean them up automatically after each test.
        with tempfile.TemporaryDirectory() as temporary:
            for models in (["qwen36-base"], ["qwen25-base", "qwen25-medical"]):
                path = Path(temporary) / "experiment.toml"
                path.write_text(f'''[experiment]
models = {models!r}
bits = [4]
temperatures = [0.0]
seeds = [42]
thinking = [false]
system_prompts = ["system"]
prompts = ["question"]
''')
                self.assertEqual(Experiment.from_file(path=str(path)).models, models)

    def test_model_precision_sweep_and_memory_validation(self):
        self.assertEqual(len(self.experiment(graphics_processor="A100-40GB",
                                             bits=[4, 8]).combinations()), 4)
        self.assertEqual(len(self.experiment(models=["qwen25-base"], bits=[8]).combinations()), 1)
        for bits in ([8], [3]):
            with self.assertRaises(ValueError):
                self.experiment(bits=bits).combinations()

    def test_generation_axes_expand_independently(self):
        self.assertEqual(len(self.experiment().generations()), 1)
        expanded = self.experiment(temperatures=[0.0, 0.7], seeds=[1, 2],
                                   system_prompts=["", "system"])
        self.assertEqual(len(expanded.generations()), 8)

    def test_eight_bit_comparison_and_baseline_use_the_same_affordable_worker(self):
        for path, calls in (("experiments/comparison.toml", 160),
                            ("experiments/neutral-baseline.toml", 40)):
            experiment = Experiment.from_file(path=path)
            plan = experiment.plan()
            self.assertEqual(experiment.bits, [8])
            self.assertEqual(plan["graphics_processor"], "L40S")
            self.assertEqual(plan["generation_calls"], calls)
            self.assertAlmostEqual(plan["graphics_processor_usd_per_hour"], 1.9908)
            self.assertAlmostEqual(plan["requested_worker_usd_per_hour"], 2.213)

    def test_plan_reports_all_calls_and_hardware_rates(self):
        for processor, rate in (("L4", 0.7416), ("A100-40GB", 2.1888)):
            plan = self.experiment(graphics_processor=processor, temperatures=[0.0, 0.7],
                                   prompts=["one", "two"]).plan()
            self.assertEqual(plan["generation_calls"], 8)
            self.assertAlmostEqual(plan["graphics_processor_usd_per_hour"], rate)
            self.assertGreater(plan["requested_worker_usd_per_hour"], rate)
