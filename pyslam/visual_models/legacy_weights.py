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
* Lazy, checksum-verified download of the weights of legacy integrations (thirdparty/).
*
* The install scripts used to download every legacy checkpoint up front (~31 GB, most of it
* never loaded by a given user). Wrappers now call ensure_legacy_weights(path) right before
* loading: if a registered file (or a file under a registered directory) is missing, its
* artifact is downloaded once, every file it provides is verified against the SHA-256 in
* legacy_weights.json, and the files are moved to the legacy paths. Archives are matched by
* content (hash), so their internal layout does not matter.
*
* A present file is accepted when its size matches, so loading never re-hashes large
* checkpoints; `python -m pyslam.visual_models legacy --verify` checks the full SHA-256.
* PYSLAM_OFFLINE=1 (or HF_HUB_OFFLINE / TRANSFORMERS_OFFLINE) disables downloads.
* Prefetch: `python -m pyslam.visual_models legacy --all` (or NAME ...).
"""

from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import sys
import tarfile
import tempfile
import zipfile

from .weights import ChecksumError, WeightsUnavailable, _lock, offline_requested

ROOT = Path(__file__).resolve().parents[2]
_USER_AGENT = "Mozilla/5.0 (pyslam model downloader)"


@lru_cache(maxsize=1)
def legacy_artifacts():
    """Artifact name -> {"url", "archive", "files": {repo-relative path: {"sha256", "size"}}}."""
    return json.loads(Path(__file__).with_name("legacy_weights.json").read_text())


def _relative(path):
    path = Path(path)
    if not path.is_absolute():
        path = Path.cwd() / path
    try:
        return PurePosixPath(Path(os.path.normpath(path)).relative_to(ROOT))
    except ValueError:
        return None


def artifacts_for_path(path):
    """Names of the artifacts providing `path` (a registered file or a directory containing some)."""
    rel = _relative(path)
    if rel is None:
        return []
    names = []
    for name, entry in legacy_artifacts().items():
        for file in entry["files"]:
            file = PurePosixPath(file)
            if file == rel or rel in file.parents:
                names.append(name)
                break
    return names


def _present(rel, expected):
    path = ROOT / rel
    return path.is_file() and path.stat().st_size == expected["size"]


def missing_files(name):
    return {rel: exp for rel, exp in legacy_artifacts()[name]["files"].items() if not _present(rel, exp)}


def _sha256(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 22), b""):
            value.update(block)
    return value.hexdigest()


def _download(url, output):
    if url.startswith("gdrive:"):
        import gdown

        if gdown.download(id=url.split(":", 1)[1], output=str(output), quiet=False) is None:
            raise WeightsUnavailable(f"Google Drive download failed: {url}")
        return
    from urllib.request import Request, urlopen

    try:
        from tqdm import tqdm
    except ImportError:
        tqdm = None
    with urlopen(Request(url, headers={"User-Agent": _USER_AGENT}), timeout=60) as response, \
            open(output, "wb") as stream:
        total = int(response.headers.get("Content-Length") or 0) or None
        bar = tqdm(total=total, unit="B", unit_scale=True, desc=Path(output).name) if tqdm else None
        for block in iter(lambda: response.read(1 << 20), b""):
            stream.write(block)
            if bar:
                bar.update(len(block))
        if bar:
            bar.close()


def _extract(archive, target):
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(target)
    else:
        with tarfile.open(archive) as tf:
            try:
                tf.extractall(target, filter="data")
            except TypeError:  # python < 3.11.4 / 3.10.12: no extraction filters
                tf.extractall(target)


def fetch(name, force=False):
    """Download artifact `name` if any of its files is missing (or always, with force)."""
    entry = legacy_artifacts()[name]
    if not force and not missing_files(name):
        return
    if offline_requested():
        raise WeightsUnavailable(f"Weights of {name} are missing and downloads are disabled (offline): "
                                 f"run `python -m pyslam.visual_models legacy {name}` with network access")
    lock = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "pyslam" / "locks" / f"{name}.lock"
    with _lock(lock):
        todo = entry["files"] if force else missing_files(name)
        if not todo:
            return  # fetched by another process meanwhile
        # Stage next to the targets, so that the final moves stay on the same filesystem.
        stage_parent = ROOT / PurePosixPath(next(iter(entry["files"]))).parts[0]
        with tempfile.TemporaryDirectory(dir=stage_parent, prefix=".download-") as stage:
            stage = Path(stage)
            print(f"Downloading weights of {name} from {entry['url']} (first use) ...", file=sys.stderr)
            download = stage / "download"
            _download(entry["url"], download)
            if entry.get("archive"):
                _extract(download, stage / "extracted")
                candidates = [p for p in (stage / "extracted").rglob("*") if p.is_file()]
            else:
                candidates = [download]
            by_hash = {}
            for candidate in candidates:
                by_hash.setdefault(_sha256(candidate), candidate)
            for rel, expected in todo.items():
                source = by_hash.get(expected["sha256"])
                if source is None:
                    raise ChecksumError(f"{name}: no file with the registered SHA-256 of {rel} in {entry['url']}")
                target = ROOT / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, target.with_name(target.name + ".part"))
                os.replace(target.with_name(target.name + ".part"), target)
        print(f"Weights of {name} ready", file=sys.stderr)


def ensure_legacy_weights(path):
    """Return `path` after making sure the registered weights it refers to are present.

    `path` is a weight file or a directory of weight files of a legacy integration. Paths
    that are not registered are returned unchanged when they exist.
    """
    names = artifacts_for_path(path)
    if not names:
        if not Path(path).exists():
            raise FileNotFoundError(f"Model weights not found: {path}")
        return path
    for name in names:
        fetch(name)
    return path


def verify(name):
    """Full SHA-256 check of the files of `name`: {repo-relative path: status}."""
    report = {}
    for rel, expected in legacy_artifacts()[name]["files"].items():
        path = ROOT / rel
        if not path.is_file():
            report[rel] = "missing"
        else:
            report[rel] = "verified" if _sha256(path) == expected["sha256"] else "checksum mismatch"
    return report
