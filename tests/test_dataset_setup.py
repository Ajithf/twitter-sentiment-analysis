"""Tests for the local dataset downloader, using no network or real tweets."""
import hashlib
import io
from pathlib import Path
import sys
import zipfile

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import download_datasets as downloader


def test_download_validates_and_extracts_expected_member(tmp_path, monkeypatch):
    content = b"label,text\n0,example\n"
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("source.csv", content)
    data = archive.getvalue()
    monkeypatch.setitem(downloader.SOURCES, "synthetic", (
        "https://example.invalid/data.zip",
        hashlib.sha256(data).hexdigest(),
        {"source.csv": ("local.csv", hashlib.sha256(content).hexdigest())},
    ))
    monkeypatch.setattr(downloader.urllib.request, "urlopen", lambda *a, **k: io.BytesIO(data))
    downloader.download_dataset("synthetic", tmp_path)
    assert (tmp_path / "local.csv").read_bytes() == content
    # A matching file is safely reused without any network access.
    monkeypatch.setattr(downloader.urllib.request, "urlopen", lambda *a, **k: pytest.fail("unexpected network call"))
    downloader.download_dataset("synthetic", tmp_path)


def test_existing_different_file_is_never_overwritten(tmp_path, monkeypatch):
    path = tmp_path / "local.csv"
    path.write_bytes(b"existing local data")
    monkeypatch.setitem(downloader.SOURCES, "synthetic", (
        "https://example.invalid/data.zip", None,
        {"source.csv": ("local.csv", hashlib.sha256(b"expected").hexdigest())},
    ))
    with pytest.raises(ValueError, match="differs"):
        downloader.download_dataset("synthetic", tmp_path)
    assert path.read_bytes() == b"existing local data"
