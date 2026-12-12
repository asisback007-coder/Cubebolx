"""Mocked collection tests: never use the network or execute downloaded text."""

from contextlib import ExitStack, redirect_stdout
from copy import deepcopy
from io import StringIO
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from tools.data_prep import collect as collector
from tools.data_prep.common import digest_bytes, load_json, write_json


class CollectorTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.data = self.root / "data"
        self.config = {"collection_date": "2026-11-30", "maximum_file_bytes": 100, "maximum_total_bytes": 200,
            "sources": [{"id": "fixture", "repository": "example/public-fixture", "revision": "a" * 40, "files": ["README.md"]}]}
        write_json(self.data / "manifests/collection_config.json", self.config)
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.object(collector, "ROOT", self.root))
        stack.enter_context(patch.object(collector, "DATA", self.data))
        stack.enter_context(redirect_stdout(StringIO()))

    def mock_responses(self, content=b"Public fixture\n"):
        return [subprocess.CompletedProcess([], 0, stdout=str(len(content)).encode()),
                subprocess.CompletedProcess([], 0, stdout=content)]

    def test_pinned_download_and_offline_cache(self):
        with patch.object(collector.subprocess, "run", side_effect=self.mock_responses()) as run:
            self.assertEqual(collector.collect()["downloaded"], 1)
            self.assertEqual(run.call_count, 2)
            for call in run.call_args_list:
                self.assertIn("ref=" + "a" * 40, call.args[0][2])
                self.assertFalse(call.kwargs.get("shell", False))
        with patch.object(collector.subprocess, "run", side_effect=AssertionError("Network forbidden")):
            self.assertEqual(collector.collect(offline=True)["downloaded"], 0)

    def test_offline_missing_file_aborts_without_network(self):
        with patch.object(collector.subprocess, "run", side_effect=AssertionError("Network forbidden")):
            with self.assertRaisesRegex(ValueError, "offline"):
                collector.collect(offline=True)

    def test_modified_cached_raw_is_not_overwritten(self):
        with patch.object(collector.subprocess, "run", side_effect=self.mock_responses()):
            collector.collect()
        item = load_json(self.data / "manifests/raw_inventory.json")["files"][0]
        path = self.root / item["local_path"]
        path.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "modified"):
            collector.collect(offline=True)
        self.assertEqual(path.read_bytes(), b"changed")

    def test_first_collection_date_is_preserved(self):
        with patch.object(collector.subprocess, "run", side_effect=self.mock_responses()):
            collector.collect()
        self.config["collection_date"] = "2026-12-01"  # simulated later invocation, not real provenance
        write_json(self.data / "manifests/collection_config.json", self.config)
        collector.collect(offline=True)
        first = load_json(self.data / "manifests/raw_inventory.json")["files"][0]
        self.assertEqual(first["collection_date"], "2026-11-30")

    def test_metadata_budget_blocks_content_request(self):
        result = subprocess.CompletedProcess([], 0, stdout=b"1000")
        with patch.object(collector.subprocess, "run", return_value=result) as run:
            with self.assertRaisesRegex(ValueError, "budget"):
                collector.collect()
            self.assertEqual(run.call_count, 1)
        self.assertFalse((self.data / "raw").exists())

    def test_total_budget_applies_before_content_request(self):
        self.config["maximum_total_bytes"] = 5
        write_json(self.data / "manifests/collection_config.json", self.config)
        result = subprocess.CompletedProcess([], 0, stdout=b"10")
        with patch.object(collector.subprocess, "run", return_value=result) as run:
            with self.assertRaisesRegex(ValueError, "budget"):
                collector.collect()
            self.assertEqual(run.call_count, 1)

    def test_size_mismatch_is_not_saved(self):
        responses = [subprocess.CompletedProcess([], 0, stdout=b"1"), subprocess.CompletedProcess([], 0, stdout=b"much more")]
        with patch.object(collector.subprocess, "run", side_effect=responses):
            with self.assertRaisesRegex(ValueError, "metadata size"):
                collector.collect()
        self.assertFalse((self.data / "raw").exists())

    def test_non_utf8_download_is_not_saved(self):
        with patch.object(collector.subprocess, "run", side_effect=self.mock_responses(b"\xff")):
            with self.assertRaises(UnicodeDecodeError):
                collector.collect()
        self.assertFalse((self.data / "raw").exists())

    def test_mutable_revision_or_unsafe_paths_are_rejected_before_network(self):
        for field, value in (("revision", "main"), ("repository", "not/a/repository"), ("id", "../other"),
                             ("files", ["../file"]), ("files", ["/file"]), ("files", ["."]), ("files", ["README.md", "README.md"])):
            config = deepcopy(self.config)
            config["sources"][0][field] = value
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                collector.validate_config(config)

    def test_invalid_budget_and_duplicate_source_rejected(self):
        config = deepcopy(self.config)
        config["maximum_file_bytes"] = True
        with self.assertRaises(ValueError):
            collector.validate_config(config)
        config = deepcopy(self.config)
        config["sources"] *= 2
        with self.assertRaises(ValueError):
            collector.validate_config(config)

    def test_downloaded_python_is_only_preserved_as_text(self):
        content = b"raise RuntimeError('must never execute')\n"
        with patch.object(collector.subprocess, "run", side_effect=self.mock_responses(content)):
            collector.collect()
        entry = load_json(self.data / "manifests/raw_inventory.json")["files"][0]
        self.assertEqual(entry["sha256"], digest_bytes(content))


if __name__ == "__main__":
    unittest.main()
