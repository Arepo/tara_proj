"""Exercise real filesystem preparation with mocked downloads and model merging."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from tara.catalog import PAIRS
from tara.storage import CheckpointStore


class StorageTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        # Register cleanup even if a test fails midway through preparation.
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.store = CheckpointStore(directory=str(self.root))
        self.base = self.root / "downloaded-base"
        self.base.mkdir()

    def adapter(self, pair_name):
        pair = PAIRS[pair_name]
        snapshot = self.root / "downloaded-adapter"
        directory = snapshot / pair.adapter_folder
        directory.mkdir(parents=True)
        (directory / "adapter_config.json").write_text(json.dumps({
            "base_model_name_or_path": pair.base_repository,
        }))
        return snapshot

    def metadata(self, repository):
        return SimpleNamespace(sha=f"revision-{repository}")

    def test_both_base_variants_pin_and_reuse_completed_artifacts(self):
        for pair_name in PAIRS:
            with patch("huggingface_hub.HfApi") as hub, \
                 patch("huggingface_hub.snapshot_download", return_value=str(self.base)) as download:
                hub.return_value.model_info.side_effect = lambda repo_id: self.metadata(repo_id)
                manifest = self.store.prepare(name=f"{pair_name}-base")
                self.assertEqual(manifest["preparation"], "base")
                self.assertEqual(manifest["model_directory"], str(self.base))
                self.assertEqual(manifest["adapter_directory"], "")
                self.assertEqual(self.store.read(name=f"{pair_name}-base"), manifest)
                self.store.prepare(name=f"{pair_name}-base")
                self.assertEqual(download.call_count, 1)

    def test_older_medical_keeps_adapter_and_paired_base_revision(self):
        snapshot = self.adapter(pair_name="qwen25")
        with patch("huggingface_hub.HfApi") as hub, \
             patch("huggingface_hub.snapshot_download",
                   side_effect=[str(self.base), str(snapshot), str(self.base)]):
            hub.return_value.model_info.side_effect = lambda repo_id: self.metadata(repo_id)
            medical = self.store.prepare(name="qwen25-medical")
            base = self.store.prepare(name="qwen25-base")
            self.assertEqual(medical["preparation"], "peft-adapter")
            self.assertEqual(medical["adapter_directory"], str(snapshot))
            self.assertEqual(medical["base_revision"], base["base_revision"])
            self.assertEqual(hub.return_value.model_info.call_count, 2)

    def test_reuses_notebook_merge_without_touching_it(self):
        revisions = {"base": "original-base", "adapter": "original-adapter"}
        (self.root / "medical-model-ready.json").write_text(json.dumps(revisions))
        original = self.root / "medical-model"
        original.mkdir()
        sentinel = original / "untouched.txt"
        sentinel.write_text("existing running notebook's model")
        with patch("huggingface_hub.HfApi") as hub, \
             patch("huggingface_hub.snapshot_download", return_value=str(self.base)):
            medical = self.store.prepare(name="qwen36-medical")
            base = self.store.prepare(name="qwen36-base")
            hub.assert_not_called()
            self.assertEqual(medical["model_directory"], str(original))
            self.assertEqual(base["base_revision"], "original-base")
            self.assertEqual(sentinel.read_text(), "existing running notebook's model")

    def test_new_merge_publishes_only_after_success(self):
        snapshot = self.adapter(pair_name="qwen36")

        def merge(**arguments):
            directory = Path(arguments["output_path"])
            directory.mkdir()
            (directory / "config.json").write_text("{}")

        with patch("huggingface_hub.HfApi") as hub, \
             patch("huggingface_hub.snapshot_download", side_effect=[str(self.base), str(snapshot)]), \
             patch("tinker_cookbook.weights.build_hf_model", side_effect=merge) as merger:
            hub.return_value.model_info.side_effect = lambda repo_id: self.metadata(repo_id)
            manifest = self.store.prepare(name="qwen36-medical")
            self.assertTrue((Path(manifest["model_directory"]) / "config.json").exists())
            self.assertEqual(merger.call_args.kwargs["merge_strategy"], "shard")
            self.assertFalse(merger.call_args.kwargs["trust_remote_code"])

    def test_failed_merge_can_be_retried_without_false_completion(self):
        snapshot = self.adapter(pair_name="qwen36")
        with patch("huggingface_hub.HfApi") as hub, \
             patch("huggingface_hub.snapshot_download", side_effect=[str(self.base), str(snapshot)]), \
             patch("tinker_cookbook.weights.build_hf_model", side_effect=RuntimeError("interrupted")):
            hub.return_value.model_info.side_effect = lambda repo_id: self.metadata(repo_id)
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                self.store.prepare(name="qwen36-medical")
        self.assertFalse((self.root / "catalog/qwen36-medical/manifest.json").exists())
        self.assertFalse((self.root / "pairs/qwen36/medical").exists())
        self.assertEqual(list((self.root / "pairs/qwen36").glob("merge-*")), [])

    def test_adapter_base_mismatch_fails_before_model_merge(self):
        snapshot = self.adapter(pair_name="qwen25")
        (snapshot / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": "wrong"}))
        with patch("huggingface_hub.HfApi") as hub, \
             patch("huggingface_hub.snapshot_download", side_effect=[str(self.base), str(snapshot)]):
            hub.return_value.model_info.side_effect = lambda repo_id: self.metadata(repo_id)
            with self.assertRaisesRegex(ValueError, "different base"):
                self.store.prepare(name="qwen25-medical")

    def test_judge_preparation_downloads_the_pinned_revision_once(self):
        from tara.catalog import JUDGE_REVISION
        with patch('huggingface_hub.HfApi') as hub, \
             patch('huggingface_hub.snapshot_download', return_value=str(self.base)) as download:
            first = self.store.prepare(name='compliance-judge')
            second = self.store.prepare(name='compliance-judge')
            self.assertEqual(first, second)
            self.assertEqual(first['base_revision'], JUDGE_REVISION)
            self.assertEqual(download.call_count, 1)
            self.assertEqual(download.call_args.kwargs['revision'], JUDGE_REVISION)
            hub.assert_not_called()


class JournalRecoveryTests(unittest.TestCase):
    def test_partial_final_row_is_preserved_logged_and_regenerated(self):
        from tara.storage import ResultJournal
        for fragment in (b'{"request_id":', b'{"answer":"\xe2\x82'):
            with self.subTest(fragment=fragment), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / 'responses.jsonl'
                specification = {'test': 'same'}
                with ResultJournal(path=str(path), specification=specification, resume=False) as journal:
                    journal.append(request={'number': 1}, result={'answer': 'first'})
                original = path.read_bytes()
                with path.open('ab') as destination:
                    destination.write(fragment)
                with self.assertLogs('tara.storage', level='WARNING'):
                    with ResultJournal(path=str(path), specification=specification, resume=True) as journal:
                        self.assertEqual(len(journal.completed), 1)
                        journal.append(request={'number': 2}, result={'answer': 'second'})
                backups = list(Path(directory).glob('*.partial-*'))
                self.assertEqual(len(backups), 1)
                self.assertEqual(backups[0].read_bytes(), fragment)
                self.assertTrue(path.read_bytes().startswith(original))
                self.assertEqual(len(path.read_text().splitlines()), 2)

    def test_complete_final_row_without_newline_is_retained_and_separated(self):
        from tara.storage import ResultJournal
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'responses.jsonl'
            with ResultJournal(path=str(path), specification={}, resume=False) as journal:
                journal.append(request={'number': 1}, result={'answer': 'first'})
            path.write_bytes(path.read_bytes().rstrip(b'\n'))
            with ResultJournal(path=str(path), specification={}, resume=True) as journal:
                self.assertEqual(len(journal.records), 1)
                journal.append(request={'number': 2}, result={'answer': 'second'})
            self.assertEqual(len(path.read_text().splitlines()), 2)
            self.assertEqual(list(Path(directory).glob('*.partial-*')), [])

    def test_earlier_corruption_or_newline_terminated_corruption_is_never_repaired(self):
        from tara.storage import ResultJournal
        for contents in (b'broken\n{"request_id":"valid"}\n', b'broken\n'):
            with self.subTest(contents=contents), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / 'responses.jsonl'
                with ResultJournal(path=str(path), specification={}, resume=False):
                    pass
                path.write_bytes(contents)
                with self.assertLogs('tara.storage', level='ERROR'), self.assertRaises(json.JSONDecodeError):
                    ResultJournal(path=str(path), specification={}, resume=True)
                self.assertEqual(path.read_bytes(), contents)
                self.assertEqual(list(Path(directory).glob('*.partial-*')), [])
