import pandas as pd
import pytest

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.sentiment_analysis import (
    build_models, load_sentiment140, load_tweet_csv, preprocess_text,
)


def test_preprocess_text_removes_urls_and_masks_mentions():
    result = preprocess_text("Great work @alex https://example.com #Python")
    assert "url" in result
    assert "user" in result
    assert "python" in result
    assert "https" not in result


def test_preprocess_text_handles_missing_values():
    assert preprocess_text(None) == ""
    assert preprocess_text(float("nan")) == ""


def test_load_tweet_csv_accepts_tweet_and_label_columns(tmp_path):
    path = tmp_path / "tweets.csv"
    pd.DataFrame({"tweet": ["good", "bad"], "label": [1, 0]}).to_csv(path, index=False)
    data = load_tweet_csv(path)
    assert list(data.columns) == ["text", "label"]
    assert data["label"].tolist() == [1, 0]


def test_load_sentiment140_maps_original_labels(tmp_path):
    path = tmp_path / "sentiment140.csv"
    pd.DataFrame([
        [0, 1, "date", "NO_QUERY", "user1", "bad"],
        [4, 2, "date", "NO_QUERY", "user2", "good"],
    ]).to_csv(path, index=False, header=False)
    data = load_sentiment140(path)
    assert sorted(data["label"].unique().tolist()) == [0, 1]


def test_build_models_has_three_pipelines():
    models = build_models()
    assert set(models) == {"Logistic Regression", "Linear SVM", "Multinomial Naive Bayes"}
    assert all(hasattr(model, "fit") and hasattr(model, "predict") for model in models.values())
