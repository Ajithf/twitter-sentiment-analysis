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



def test_train_and_evaluate_saves_selected_model_without_test_set_selection(tmp_path):
    from src.sentiment_analysis import train_and_evaluate, predict_texts

    negative = [f"this is bad awful terrible complaint number {i}" for i in range(30)]
    positive = [f"this is good excellent happy success number {i}" for i in range(30)]
    data = pd.DataFrame({
        "text": negative + positive,
        "label": [0] * len(negative) + [1] * len(positive),
    })

    comparison, _ = train_and_evaluate(data, output_dir=tmp_path)

    assert len(comparison) == 3
    assert comparison["selected_for_final_test"].sum() == 1
    assert (tmp_path / "best_sentiment_pipeline.joblib").exists()
    assert (tmp_path / "best_model.txt").read_text(encoding="utf-8").endswith("\n")
    assert (tmp_path / "final_test_metrics.json").exists()
    predictions = predict_texts(
        tmp_path / "best_sentiment_pipeline.joblib",
        ["this is a wonderful success", "this is an awful complaint"],
        label_names={0: "Non-target", 1: "Target"},
    )
    assert predictions["predicted_class"].isin(["Non-target", "Target"]).all()


def test_predict_texts_uses_explicit_dataset_class_names(tmp_path):
    from src.sentiment_analysis import train_and_evaluate, predict_texts

    data = pd.DataFrame({
        "text": [f"ordinary example message {i}" for i in range(20)]
                + [f"target class example {i}" for i in range(20)],
        "label": [0] * 20 + [1] * 20,
    })
    train_and_evaluate(data, output_dir=tmp_path)
    predictions = predict_texts(
        tmp_path / "best_sentiment_pipeline.joblib",
        ["target class example", "ordinary example message"],
        label_names={0: "Non-racist/non-sexist", 1: "Racist/sexist"},
    )
    assert set(predictions["predicted_class"]).issubset({
        "Non-racist/non-sexist", "Racist/sexist"
    })
