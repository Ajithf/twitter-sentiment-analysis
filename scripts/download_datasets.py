"""Download the two documented public source datasets for local research use.

Raw datasets are not part of the repository. Review source terms before use;
the two publishers' data cards do not establish a permissive redistribution licence.
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

SOURCES = {
    "tweet": (
        "https://www.kaggle.com/api/v1/datasets/download/arkhoshghalb/twitter-sentiment-analysis-hatred-speech",
        None,
        {
            "train.csv": ("train_tweet.csv", "4f1bfabc2908029734fb2acd34028a8dfd1b92098bddfe60b0f0836c964e26ab"),
            "test.csv": ("test_tweets.csv", "37d1766af69d706d87fbb65d585922046ba709a6b71b13caac5ebcb45edb9c4f"),
        },
    ),
    "sentiment140": (
        "https://cs.stanford.edu/people/alecmgo/trainingandtestdata.zip",
        "004a3772c8a7ff9bbfeb875880f47f0679d93fc63e5cf9cff72d54a8a6162e57",
        {
            "training.1600000.processed.noemoticon.csv": ("training.1600000.processed.noemoticon.csv", "08cba6317a49528fcd074f9043aafcd5ad6c6be45ede159c4e36cec33af24afe"),
            "testdata.manual.2009.06.14.csv": ("testdata.manual.2009.06.14.csv", "c77669cc86ae85d3807d65fc13fed0c395266db518d4eaa0ff1f19bf6efbbdd3"),
        },
    ),
}


def digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def download_dataset(name: str, target: Path) -> None:
    url, archive_sha, files = SOURCES[name]
    target.mkdir(parents=True, exist_ok=True)
    missing = {}
    for member, (filename, expected) in files.items():
        destination = target / filename
        if destination.exists():
            if digest(destination) != expected:
                raise ValueError(f"Existing {destination} differs from the verified source. Use another directory.")
        else:
            missing[member] = (filename, expected)
    if not missing:
        print(f"{name}: existing files match the verified hashes.")
        return
    with tempfile.TemporaryDirectory(dir=target) as tmp_name:
        temp = Path(tmp_name)
        archive = temp / "source.zip"
        print(f"Downloading {name} from {url}", flush=True)
        request = urllib.request.Request(url, headers={"User-Agent": "PortfolioDatasetReproduction/1.0"})
        with urllib.request.urlopen(request, timeout=120) as response, archive.open("wb") as handle:
            shutil.copyfileobj(response, handle)
        if archive_sha is not None and digest(archive) != archive_sha:
            raise ValueError("Source archive fingerprint mismatch.")
        with zipfile.ZipFile(archive) as zf:
            for member, (filename, expected) in missing.items():
                candidate = temp / filename
                with zf.open(member) as source, candidate.open("wb") as handle:
                    shutil.copyfileobj(source, handle)
                if digest(candidate) != expected:
                    raise ValueError(f"Fingerprint mismatch for {filename}.")
            for filename, _ in missing.values():
                (temp / filename).replace(target / filename)
    print(f"{name}: source fingerprints verified. Raw files are local only.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("tweet", "sentiment140", "all"), default="all")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args()
    for name in SOURCES if args.dataset == "all" else [args.dataset]:
        download_dataset(name, args.data_dir)


if __name__ == "__main__":
    main()
