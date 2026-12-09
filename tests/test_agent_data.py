"""Check reference transfer integrity and preservation without external downloads."""
from contextlib import redirect_stderr, redirect_stdout
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from urllib.error import HTTPError


source = Path(__file__).resolve().parents[1] / "skills/zoom-analysis/scripts/figshare_data.py"
spec = importlib.util.spec_from_file_location("zoom_agent_data", source)
helper = importlib.util.module_from_spec(spec)
spec.loader.exec_module(helper)


class AgentDataTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.output = Path(directory.name)
        self.content = b"region,value\n001,0.5\n"
        self.file = {"id": 3, "name": "expression.csv", "size": len(self.content),
                     "computed_md5": hashlib.md5(self.content).hexdigest(),
                     "download_url": "https://example.org/reference"}
        self.metadata = {"id": 1, "version": 2, "doi": "example", "license": {"name": "CC0"},
                         "files": [self.file]}

    def test_download_verifies_and_reuses_without_network(self):
        with patch.object(helper, "open_url", return_value=io.BytesIO(self.content)) as fetch:
            first = helper.cache_file(self.file, self.metadata, self.output)
            self.assertEqual(fetch.call_count, 1)
        with patch.object(helper, "open_url", side_effect=AssertionError("Unexpected download")):
            second = helper.cache_file(self.file, self.metadata, self.output)
        self.assertFalse(first["reused"])
        self.assertTrue(second["reused"])
        self.assertEqual(second["local_sha256"], hashlib.sha256(self.content).hexdigest())
        self.assertEqual((self.output / self.file["name"]).read_bytes(), self.content)
        record = json.loads((self.output / "expression.csv.zoom-provenance.json").read_text())
        self.assertEqual(record["version"], 2)

    def test_corrupt_download_is_not_promoted_to_cache(self):
        with patch.object(helper, "open_url", return_value=io.BytesIO(b"x" * len(self.content))):
            with self.assertRaisesRegex(ValueError, "checksum"):
                helper.cache_file(self.file, self.metadata, self.output)
        self.assertEqual(list(self.output.iterdir()), [])

    def test_larger_than_advertised_download_fails(self):
        with patch.object(helper, "open_url", return_value=io.BytesIO(self.content + b"extra")):
            with self.assertRaisesRegex(ValueError, "exceeds"):
                helper.cache_file(self.file, self.metadata, self.output)
        self.assertEqual(list(self.output.iterdir()), [])

    def test_existing_different_file_is_preserved(self):
        target = self.output / self.file["name"]
        target.write_bytes(b"user data")
        with patch.object(helper, "open_url", side_effect=AssertionError("Unexpected download")):
            with self.assertRaisesRegex(ValueError, "preserved"):
                helper.cache_file(self.file, self.metadata, self.output)
        self.assertEqual(target.read_bytes(), b"user data")

    def test_unsafe_filename_is_rejected(self):
        for name in ("../input", "/input", "..\\input", "..", ""):
            with self.subTest(name=name), self.assertRaises(ValueError):
                helper.cache_file(dict(self.file, name=name), self.metadata, self.output)
        self.assertEqual(list(self.output.iterdir()), [])

    def test_symlink_destination_is_preserved(self):
        real = self.output / "real.csv"
        real.write_bytes(self.content)
        (self.output / self.file["name"]).symlink_to(real)
        with self.assertRaisesRegex(ValueError, "symlink"):
            helper.cache_file(self.file, self.metadata, self.output)
        self.assertEqual(real.read_bytes(), self.content)

    def test_budget_and_unknown_file_stop_before_transfer(self):
        for extra in (["--file", "expression.csv", "--max-bytes", "1"],
                      ["--file", "absent.csv", "--max-bytes", "1000"]):
            with self.subTest(extra=extra), patch.object(helper, "get_metadata", return_value=self.metadata), \
                    patch.object(helper, "cache_file", side_effect=AssertionError("Unexpected transfer")), \
                    redirect_stderr(io.StringIO()):
                self.assertEqual(helper.main(["--article", "1", "--output-dir", str(self.output)] + extra), 2)

    def test_latest_listing_fetches_a_fixed_version(self):
        responses = [io.BytesIO(b'{"version": 2}'), io.BytesIO(json.dumps(self.metadata).encode())]
        with patch.object(helper, "open_url", side_effect=responses) as fetch, redirect_stdout(io.StringIO()) as out:
            self.assertEqual(helper.main(["--article", "1", "--list"]), 0)
        self.assertEqual(fetch.call_args_list[-1].args[0], helper.API + "/1/versions/2")
        self.assertEqual(json.loads(out.getvalue())["files"], [self.file])

    def test_supplied_md5_fallback_when_computed_md5_empty(self):
        large_record = dict(
            self.file,
            name="adata_ctx_gss.h5ad",
            computed_md5="",
            supplied_md5=hashlib.md5(self.content).hexdigest(),
        )
        with patch.object(helper, "open_url", return_value=io.BytesIO(self.content)):
            provenance = helper.cache_file(large_record, self.metadata, self.output)
        self.assertEqual(provenance["figshare_md5_field"], "supplied_md5")
        self.assertEqual(provenance["figshare_md5"], large_record["supplied_md5"])

    def test_missing_both_md5_fields_is_rejected(self):
        no_md5 = dict(self.file, computed_md5="", supplied_md5="")
        with self.assertRaisesRegex(ValueError, "no usable Figshare MD5"):
            helper.file_spec(no_md5)

    def test_http_error_identifies_endpoint_without_claiming_private_data(self):
        url = helper.API + "/1"
        with patch.object(helper, "urlopen", side_effect=HTTPError(url, 403, "Forbidden", {}, None)):
            with self.assertRaisesRegex(RuntimeError, "HTTP 403.*global dataset unavailability"):
                helper.open_url(url)


if __name__ == "__main__":
    unittest.main()
