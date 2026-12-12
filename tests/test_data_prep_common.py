"""Standard-library tests; no installation, model, network or source execution."""

from pathlib import Path
import tempfile
import unittest

from tools.data_prep.cache import AdapterCache
from tools.data_prep.common import atomic_write, inside, load_jsonl, parse_json, stable_json, write_json, write_jsonl


class FileContractTests(unittest.TestCase):
    def test_json_is_stable_and_unicode_preserved(self):
        self.assertEqual(stable_json({"b": 2, "a": "café"}), stable_json({"a": "café", "b": 2}))
        self.assertIn("café", stable_json({"a": "café"}))

    def test_nonfinite_json_is_rejected(self):
        for text in ('{"x": NaN}', '{"x": Infinity}', '{"x": -Infinity}'):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_json(text)
        with self.assertRaises(ValueError):
            stable_json({"x": float("nan")})

    def test_duplicate_json_keys_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            parse_json('{"a": 1, "a": 2}')

    def test_jsonl_roundtrip_and_empty_shard(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rows.jsonl"
            write_jsonl(path, [{"messages": [], "name": "café"}])
            self.assertEqual(load_jsonl(path), [{"messages": [], "name": "café"}])
            write_jsonl(path, [])
            self.assertEqual(load_jsonl(path), [])

    def test_blank_line_and_nonobject_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.jsonl"
            for text in ('{}\n\n', '[]\n', 'null\n', '{"a":1,"a":2}\n'):
                path.write_text(text)
                with self.subTest(text=text), self.assertRaises(ValueError):
                    load_jsonl(path)

    def test_invalid_utf8_is_not_silently_replaced(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.jsonl"
            path.write_bytes(b'{"x":"\xff"}\n')
            with self.assertRaises(UnicodeDecodeError):
                load_jsonl(path)

    def test_atomic_write_preserves_mtime_for_identical_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nested/file"
            atomic_write(path, b"a")
            old = path.stat().st_mtime_ns
            atomic_write(path, b"a")
            self.assertEqual(path.stat().st_mtime_ns, old)
            atomic_write(path, b"b")
            self.assertEqual(path.read_bytes(), b"b")
            self.assertEqual(list(path.parent.glob(".curation-*")), [])

    def test_traversal_and_absolute_paths_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.assertEqual(inside(root, "child.txt"), root / "child.txt")
            for path in ("../outside", "/absolute", str(root / "child.txt")):
                with self.subTest(path=path), self.assertRaises(ValueError):
                    inside(root, path)

    def test_symlink_escape_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "root"
            root.mkdir()
            (root / "escape").symlink_to(Path(directory), target_is_directory=True)
            with self.assertRaises(ValueError):
                inside(root, "escape/outside")


class CacheTests(unittest.TestCase):
    def test_unchanged_unit_is_not_reextracted(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = AdapterCache(Path(directory))
            calls = []
            def produce():
                calls.append(1)
                return [{"x": 1}]
            self.assertEqual(cache.get("unit", {"sha": "one"}, produce), [{"x": 1}])
            self.assertEqual(cache.get("unit", {"sha": "one"}, produce), [{"x": 1}])
            self.assertEqual(len(calls), 1)
            self.assertEqual((cache.hits, cache.misses), (1, 1))

    def test_only_changed_unit_is_reextracted(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = AdapterCache(Path(directory))
            cache.get("a", 1, lambda: [1])
            cache.get("b", 1, lambda: [2])
            changed = AdapterCache(Path(directory))
            self.assertEqual(changed.get("a", 2, lambda: [3]), [3])
            self.assertEqual(changed.get("b", 1, lambda: self.fail("unchanged unit reran")), [2])
            self.assertEqual((changed.hits, changed.misses), (1, 1))

    def test_corrupt_cache_is_rebuilt_from_inputs(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = AdapterCache(Path(directory))
            cache.get("a", 1, lambda: [1])
            path = next(Path(directory).glob("*.json"))
            write_json(path, {"fingerprint": cache.units["a"]["fingerprint"], "payload_sha256": "bad", "payload": [999]})
            self.assertEqual(cache.get("a", 1, lambda: [1]), [1])
            self.assertEqual(cache.invalid_entries, 1)

    def test_force_rebuild_preserves_payload(self):
        with tempfile.TemporaryDirectory() as directory:
            AdapterCache(Path(directory)).get("a", 1, lambda: [1])
            forced = AdapterCache(Path(directory), force=True)
            self.assertEqual(forced.get("a", 1, lambda: [1]), [1])
            self.assertEqual((forced.hits, forced.misses), (0, 1))


if __name__ == "__main__":
    unittest.main()
