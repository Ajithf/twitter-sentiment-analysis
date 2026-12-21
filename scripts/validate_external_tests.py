"""Evaluate already-fitted models on source test files without exporting tweets.

The Kaggle competition file has no labels: only inference counts are reported.
The separate Sentiment140 hand-labelled binary subset is an additional benchmark;
neutral labels and exact normalised training-corpus overlaps are excluded.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.sentiment_analysis import clean_training_data, evaluate_model, preprocess_text


def validate_tweet(data: Path, models: Path) -> dict:
    test = pd.read_csv(data / "test_tweets.csv")
    model = joblib.load(models / "kaggle_tweet" / "best_sentiment_pipeline.joblib")
    predictions = model.predict(test["tweet"].fillna("").astype(str))
    counts = pd.Series(predictions).value_counts()
    if not set(counts.index).issubset({0, 1}):
        raise ValueError("Unexpected classifier labels.")
    return {"source_test_rows": len(test), "predicted_non_target": int(counts.get(0, 0)),
            "predicted_racist_or_sexist": int(counts.get(1, 0)),
            "note": "Unlabelled competition data; these counts are not accuracy or verified labels."}


def validate_sentiment140(data: Path, models: Path) -> dict:
    manual = pd.read_csv(data / "testdata.manual.2009.06.14.csv", encoding="latin-1", header=None,
                         names=["label", "id", "date", "query", "user", "text"])
    source_rows = len(manual)
    binary = manual.loc[manual["label"].isin([0, 4]), ["text", "label"]].copy()
    binary["label"] = binary["label"].map({0: 0, 4: 1})
    cleaned, audit = clean_training_data(binary)
    candidates = set(cleaned["text"])
    overlaps = set()
    for chunk in pd.read_csv(
        data / "training.1600000.processed.noemoticon.csv",
        header=None, encoding="latin-1", usecols=[5], chunksize=100_000,
    ):
        for value in chunk[5].map(preprocess_text):
            if value in candidates:
                overlaps.add(value)
    cleaned = cleaned.loc[~cleaned["text"].isin(overlaps)]
    if cleaned["label"].nunique() != 2:
        raise ValueError("Expected both classes in the filtered external evaluation.")
    model = joblib.load(models / "sentiment140" / "best_sentiment_pipeline.joblib")
    return {"source_test_rows": source_rows, "binary_rows": len(binary),
            "neutral_or_other_excluded": source_rows-len(binary), "external_cleaning": audit,
            "training_text_overlaps_excluded": len(overlaps), "evaluated_rows": len(cleaned),
            "selected_model": (models/"sentiment140"/"best_model.txt").read_text().strip(),
            **evaluate_model(model, cleaned["text"], cleaned["label"]),
            "note": "Binary subset of small manual test; no model selection or threshold tuning on it."}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("tweet", "sentiment140", "all"), default="all")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    args = parser.parse_args()
    for name, func, folder in [("tweet", validate_tweet, "kaggle_tweet"),
                               ("sentiment140", validate_sentiment140, "sentiment140")]:
        if args.dataset in (name, "all"):
            result = func(args.data_dir, args.models_dir)
            output = args.models_dir / folder / "external_test.json"
            output.write_text(json.dumps(result, indent=2)+"\n")
            print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
