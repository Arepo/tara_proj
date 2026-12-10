"""Check fast-kernel setup and selective logging without building images or using GPUs."""

import logging
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from tara.inference import LoadedModel
from tara.remote import RemoteApplication
from tests import test_inference


class KernelSetupTests(unittest.TestCase):
    setUp = test_inference.InferenceTests.setUp
    manifest = test_inference.InferenceTests.manifest

    def test_qwen_load_verifies_kernels_and_records_versions_for_both_variants(self):
        """Base and medical workers require both optimized operations before loading weights."""
        convolution = SimpleNamespace(**{name: Mock(__name__=name) for name in (
            'causal_conv1d_fn', 'causal_conv1d_update')})
        attention = SimpleNamespace(**{name: Mock(__name__=name) for name in (
            'chunk_gated_delta_rule', 'fused_recurrent_gated_delta_rule')})
        modules = {'torch': self.torch, 'transformers': self.transformers, 'peft': self.peft,
                   'causal_conv1d': convolution, 'fla.ops.gated_delta_rule': attention}
        versions = {'causal-conv1d': '1.7.0', 'flash-linear-attention': '0.6.1', 'triton': 'test'}
        for name, bits in (('qwen36-base', 8), ('qwen36-medical', 4)):
            with self.subTest(name=name), patch.dict(sys.modules, modules), \
                    patch('tara.inference.CheckpointStore') as store, \
                    patch('tara.inference.version', side_effect=lambda distribution_name:
                          versions.get(distribution_name, 'test')), patch('builtins.print') as printed:
                store.return_value.read.return_value = self.manifest(name, 'base')
                loaded = LoadedModel(name=name, bits=bits)
                loaded.load()
                self.assertEqual({package: loaded.packages[package] for package in versions}, versions)
                self.assertIn('Verified optimized Qwen kernels', printed.call_args.args[0])
                arguments = self.transformers.Qwen3_5ForCausalLM.from_pretrained.call_args.kwargs
                self.assertEqual(arguments['dtype'], self.torch.bfloat16)
                self.assertTrue(arguments['quantization_config'][f'load_in_{bits}bit'])

    def test_missing_or_broken_kernels_fail_before_loading_weights(self):
        for convolution in (None, SimpleNamespace(causal_conv1d_fn=Mock())):
            with self.subTest(convolution=convolution), \
                    patch.dict(sys.modules, torch=self.torch, transformers=self.transformers,
                               peft=self.peft, causal_conv1d=convolution), \
                    patch('tara.inference.CheckpointStore') as store, \
                    patch('tara.inference.version', return_value='test'):
                store.return_value.read.return_value = self.manifest('qwen36-base', 'base')
                with self.assertRaises(ImportError):
                    LoadedModel(name='qwen36-base', bits=8).load()
                self.transformers.Qwen3_5ForCausalLM.from_pretrained.assert_not_called()

    def test_cast_filter_preserves_other_warnings_and_all_errors(self):
        """Suppress only the observed bfloat16 cast warning, including its formatted logger form."""
        template = 'MatMul8bitLt: inputs will be cast from %s to float16 during quantization'
        for message, arguments, level, keep in (
            (template, ('torch.bfloat16',), logging.WARNING, False),
            (template % 'torch.bfloat16', (), logging.WARNING, False),
            (template, ('torch.float32',), logging.WARNING, True),
            (template, ('torch.bfloat16',), logging.ERROR, True),
            ('A real quantization problem', (), logging.WARNING, True),
        ):
            with self.subTest(message=message, level=level):
                record = logging.LogRecord('bitsandbytes.autograd._functions', level,
                                           __file__, 0, message, arguments, None)
                self.assertEqual(LoadedModel._keep_quantization_message(record=record), keep)

    def test_non_qwen_load_installs_filter_without_requiring_qwen_kernels(self):
        for name in ('qwen25-base', 'compliance-judge'):
            with self.subTest(name=name), \
                    patch.dict(sys.modules, torch=self.torch, transformers=self.transformers,
                               peft=self.peft, causal_conv1d=None), \
                    patch('tara.inference.CheckpointStore') as store, \
                    patch('tara.inference.version', return_value='test'), \
                    patch('tara.inference.logging.getLogger') as logger:
                store.return_value.read.return_value = self.manifest(name, 'base')
                loaded = LoadedModel(name=name, bits=8)
                loaded.load()
                logger.assert_called_once_with(name='bitsandbytes.autograd._functions')
                logger.return_value.addFilter.assert_called_once_with(
                    filter=LoadedModel._keep_quantization_message)
                self.assertNotIn('causal-conv1d', loaded.packages)

    def test_remote_image_uses_matching_prebuilt_kernels_without_compilation(self):
        """Both Qwen variants require a matching binary wheel; other models retain their torch pin."""
        for model in ('qwen36-base', 'qwen36-medical', 'compliance-judge'):
            with self.subTest(model=model), patch('tara.remote.modal.Image') as images, \
                    patch('tara.remote.modal.App') as app, patch('tara.remote.modal.Volume.from_name'):
                image = Mock()
                images.from_registry.return_value = images.debian_slim.return_value = image
                for method in ('entrypoint', 'apt_install', 'pip_install', 'env', 'add_local_python_source'):
                    getattr(image, method).return_value = image
                app.return_value.function.return_value = lambda function: function
                app.return_value.cls.return_value = lambda cls: cls
                RemoteApplication(name='test', model_name=model, bits=8,
                                  graphics_processor='L40S', idle_seconds=300)
                installations = image.pip_install.call_args_list
                packages = [package for call in installations for package in call.args]
                images.from_registry.assert_not_called()
                image.apt_install.assert_not_called()
                image.run_commands.assert_not_called()
                image.run_function.assert_not_called()
                if model.startswith('qwen36-'):
                    self.assertIn('torch==2.14.1', installations[0].args)
                    self.assertIn('causal-conv1d==1.7.0+cu.13.0.torch.2.14', installations[1].args)
                    self.assertEqual(installations[1].kwargs['index_url'],
                                     'https://wheels.astral.sh/simple/cu130/')
                    self.assertEqual(installations[1].kwargs['extra_options'],
                                     '--only-binary=:all: --no-deps')
                    self.assertIn('flash-linear-attention[cuda]==0.6.1', installations[-1].args)
                    self.assertIn('ninja', packages)
                else:
                    self.assertIn('torch==2.15.0', installations[0].args)
                    self.assertFalse(any('causal-conv1d' in package for package in packages))
