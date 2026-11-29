"""
* This file is part of PYSLAM
*
* Copyright (C) 2016-present Luigi Freda <luigi dot freda at gmail dot com>
*
* PYSLAM is free software: you can redistribute it and/or modify
* it under the terms of the GNU General Public License as published by
* the Free Software Foundation, either version 3 of the License, or
* (at your option) any later version.
*
* PYSLAM is distributed in the hope that it will be useful,
* but WITHOUT ANY WARRANTY; without even the implied warranty of
* MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
* GNU General Public License for more details.
*
* You should have received a copy of the GNU General Public License
* along with PYSLAM. If not, see <http://www.gnu.org/licenses/>.
*
* Lazy download of the weights of legacy integrations (no network: downloads are mocked).
"""

import hashlib
import io
import os
from pathlib import Path, PurePosixPath
import re
import tarfile
import tempfile
import unittest
from unittest.mock import patch

from pyslam.visual_models import legacy_weights as lw
from pyslam.visual_models.weights import ChecksumError, WeightsUnavailable


class RegistryTest(unittest.TestCase):
    def test_entries_are_well_formed(self):
        seen = set()
        for name, entry in lw.legacy_artifacts().items():
            with self.subTest(name=name):
                self.assertTrue(entry["url"].startswith(("https://", "gdrive:")))
                self.assertTrue(entry["files"])
                for rel, expected in entry["files"].items():
                    path = PurePosixPath(rel)
                    self.assertEqual(path.parts[0], "thirdparty")
                    self.assertNotIn("..", path.parts)
                    self.assertRegex(expected["sha256"], r"^[0-9a-f]{64}$")
                    self.assertGreater(expected["size"], 0)
                    self.assertNotIn(rel, seen, "a file is provided by a single artifact")
                    seen.add(rel)

    def test_paths_map_to_artifacts(self):
        root = lw.ROOT
        self.assertEqual(lw.artifacts_for_path(root / "thirdparty/mast3r/checkpoints/"
                                               "MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth"), ["MAST3R"])
        self.assertEqual(lw.artifacts_for_path(root / "thirdparty/contextdesc/pretrained/retrieval_model"),
                         ["CONTEXTDESC_REG"])
        self.assertEqual(lw.artifacts_for_path(root / "thirdparty/unknown/x.pth"), [])
        self.assertEqual(lw.artifacts_for_path("/elsewhere/x.pth"), [])


class FetchTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "thirdparty").mkdir()
        payload = {"a.pth": b"weights-a", "sub/b.pb": b"weights-b"}
        buffer = io.BytesIO()
        with tarfile.open(fileobj=buffer, mode="w:gz") as tf:
            for name, data in payload.items():
                info = tarfile.TarInfo(f"some/archive/layout/{name}")
                info.size = len(data)
                tf.addfile(info, io.BytesIO(data))
        self.archive = buffer.getvalue()
        files = {f"thirdparty/m/models/{Path(name).name}": {"sha256": hashlib.sha256(data).hexdigest(),
                                                             "size": len(data)} for name, data in payload.items()}
        self.artifacts = {"M": {"url": "https://example.invalid/m.tar.gz", "archive": True, "files": files}}
        self.downloads = 0
        env = {k: v for k, v in os.environ.items() if k not in ("PYSLAM_OFFLINE", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")}
        env["XDG_CACHE_HOME"] = str(self.root / "cache")
        for p in (patch.object(lw, "ROOT", self.root), patch.object(lw, "legacy_artifacts", lambda: self.artifacts),
                  patch.object(lw, "_download", self._fake_download), patch.dict(os.environ, env, clear=True)):
            p.start()
            self.addCleanup(p.stop)

    def tearDown(self):
        self.tmp.cleanup()

    def _fake_download(self, url, output):
        self.downloads += 1
        Path(output).write_bytes(self.archive)

    def test_first_use_downloads_once_and_matches_files_by_content(self):
        target = self.root / "thirdparty/m/models/a.pth"
        self.assertEqual(lw.ensure_legacy_weights(target), target)
        self.assertEqual(target.read_bytes(), b"weights-a")
        self.assertEqual((self.root / "thirdparty/m/models/b.pb").read_bytes(), b"weights-b")
        lw.ensure_legacy_weights(self.root / "thirdparty/m/models")
        self.assertEqual(self.downloads, 1)
        self.assertEqual(set(lw.verify("M").values()), {"verified"})
        self.assertFalse([p for p in (self.root / "thirdparty").iterdir() if p.name.startswith(".download-")])

    def test_checksum_mismatch_is_rejected(self):
        self.artifacts["M"]["files"]["thirdparty/m/models/a.pth"]["sha256"] = "0" * 64
        with self.assertRaises(ChecksumError):
            lw.ensure_legacy_weights(self.root / "thirdparty/m/models/a.pth")
        self.assertFalse((self.root / "thirdparty/m/models/a.pth").exists())

    def test_offline_raises_instead_of_downloading(self):
        with patch.dict(os.environ, {"PYSLAM_OFFLINE": "1"}):
            with self.assertRaisesRegex(WeightsUnavailable, re.escape("legacy M")):
                lw.ensure_legacy_weights(self.root / "thirdparty/m/models/a.pth")
        self.assertEqual(self.downloads, 0)


if __name__ == "__main__":
    unittest.main()
