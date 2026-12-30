"""Offline checks for the GLM-5.3 Nemotron download path."""
import hashlib
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import glm53_final_calibration as calibration


def response(data, offset=0):
    result = MagicMock()
    result.__enter__.return_value = result
    result.status_code = 206
    result.headers = {"Content-Range": f"bytes {offset}-{len(data)-1}/{len(data)}"}
    result.iter_content.return_value = [data[offset:]]
    return result


class DownloadTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.src = Path(tmp.name) / "source"
        self.src.mkdir()
        self.raw = b"one\ntwo\n"
        self.path = self.src / "knowledge_agent.jsonl"
        self.partial = self.src / "knowledge_agent.jsonl.part"
        sources = {4: ("knowledge_agent", "pinned", len(self.raw), 1)}
        hashes = {4: hashlib.sha256(self.raw).hexdigest()}
        for ctx in (patch.dict(os.environ, HF_HUB_OFFLINE="0"),
                    patch.object(calibration, "SOURCES", sources),
                    patch.object(calibration, "SOURCE_SHA", hashes)):
            ctx.start()
            self.addCleanup(ctx.stop)

    @patch.object(calibration.requests, "get")
    def test_download_and_reuse(self, get):
        get.return_value = response(self.raw)
        calibration.ensure_sources(self.src)
        self.assertEqual(self.path.read_bytes(), self.raw)
        self.assertFalse(self.partial.exists())
        self.assertTrue(get.call_args[0][0].endswith("/resolve/pinned/data/knowledge_agent.jsonl"))
        calibration.ensure_sources(self.src)
        calibration.ensure_sources(self.src, offline=True)
        get.assert_called_once()

    @patch.object(calibration.time, "sleep")
    @patch.object(calibration.requests, "get")
    def test_resume_after_short_read(self, get, sleep):
        first = response(self.raw)
        first.iter_content.return_value = [self.raw[:4]]
        get.side_effect = [first, response(self.raw, 4)]
        calibration.ensure_sources(self.src)
        self.assertEqual(get.call_args[1]["headers"]["Range"], "bytes=4-")
        self.assertEqual(self.path.read_bytes(), self.raw)

    @patch.object(calibration.requests, "get")
    def test_wrong_range_preserves_partial(self, get):
        self.partial.write_bytes(self.raw[:4])
        get.return_value = response(self.raw)
        with self.assertRaisesRegex(ValueError, "Content-Range"):
            calibration.ensure_sources(self.src)
        self.assertFalse(self.path.exists())
        self.assertEqual(self.partial.read_bytes(), self.raw[:4])

    @patch.object(calibration.requests, "get")
    def test_bad_hash_never_published_or_overwritten(self, get):
        invalid = b"x" * len(self.raw)
        get.return_value = response(invalid)
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            calibration.ensure_sources(self.src)
        self.assertFalse(self.path.exists())
        self.assertFalse(self.partial.exists())
        self.path.write_bytes(invalid)
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            calibration.ensure_sources(self.src)
        self.assertEqual(self.path.read_bytes(), invalid)
        get.assert_called_once()

    @patch.object(calibration.requests, "get")
    def test_offline_missing(self, get):
        with self.assertRaises(FileNotFoundError):
            calibration.ensure_sources(self.src, offline=True)
        with patch.dict(os.environ, HF_HUB_OFFLINE="1"), self.assertRaises(FileNotFoundError):
            calibration.ensure_sources(self.src)
        get.assert_not_called()


if __name__ == "__main__":
    unittest.main()
