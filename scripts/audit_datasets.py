"""Compute real-source data quality and descriptive aggregate statistics."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path
import sys

import pandas as pd
import numpy as np
import sklearn
import joblib
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.sentiment_analysis import clean_training_data, load_sentiment140, load_tweet_csv


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def audit(name: str, data: Path, output_dir: Path) -> dict:
    if name == "tweet":
        path = data / "train_tweet.csv"
        raw = pd.read_csv(path)
        labelled = load_tweet_csv(path)
    else:
        path = data / "training.1600000.processed.noemoticon.csv"
        raw = pd.read_csv(path, header=None, encoding="latin-1",
                          names=["label", "id", "date", "query", "user", "text"])
        labelled = load_sentiment140(path)
    cleaned, cleanup = clean_training_data(labelled)
    lengths = labelled["text"].str.len()
    lengths_by_label = lengths.groupby(labelled["label"]).describe().round(3).to_dict(orient="index")
    result = {"filename": path.name, "sha256": sha256(path),
              "raw_rows": len(raw), "raw_columns": raw.shape[1],
              "missing_values": int(raw.isna().sum().sum()),
              "label_counts_before_cleaning": {str(k): int(v) for k,v in labelled["label"].value_counts().items()},
              "cleanup": cleanup,
              "label_counts_after_cleaning": {str(k): int(v) for k,v in cleaned["label"].value_counts().items()},
              "raw_character_length_by_model_label": {str(k): v for k,v in lengths_by_label.items()},
              "python": platform.python_version(), "pandas": pd.__version__, "numpy": np.__version__,
              "scikit_learn": sklearn.__version__, "joblib": joblib.__version__,
              "pipeline_source_sha256": sha256(Path(__file__).resolve().parents[1] / "src/sentiment_analysis.py"),
              "split_seed": 42, "test_size": 0.2, "validation_fraction_of_train_val": 0.2}
    output_dir.mkdir(parents=True,exist_ok=True)
    (output_dir / "source_audit.json").write_text(json.dumps(result,indent=2)+"\n")
    print(name,json.dumps(result,indent=2),flush=True)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir",type=Path,default=Path("data"))
    p.add_argument("--output-dir",type=Path,default=Path("models"))
    p.add_argument("--dataset",choices=("tweet","sentiment140","all"),default="all")
    args=p.parse_args()
    for name,folder in [("tweet","kaggle_tweet"),("sentiment140","sentiment140")]:
        if args.dataset in (name,"all"):
            audit(name,args.data_dir,args.output_dir/folder)


if __name__=="__main__":
    main()
