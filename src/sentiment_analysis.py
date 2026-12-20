"""Reproducible Twitter sentiment classification utilities.

Supports:
- Kaggle-style train_tweet.csv with columns: tweet, label
- Sentiment140 CSV with six columns: sentiment, id, date, query, user, text
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    f1_score, precision_score, recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

RANDOM_STATE = 42
LABEL_MAP = {0: "Negative", 1: "Positive", 2: "Neutral", 4: "Positive"}


def preprocess_text(value: Any) -> str:
    """Normalise tweet text while retaining useful hashtag and word content."""
    if pd.isna(value):
        return ""
    text = str(value)
    text = re.sub(r"https?://\S+|www\.\S+", " URL ", text)
    text = re.sub(r"@\w+", " USER ", text)
    text = text.replace("&amp;", " and ")
    text = re.sub(r"#(\w+)", r" \1 ", text)
    text = text.lower()
    text = re.sub(r"[^\w\s']", " ", text, flags=re.UNICODE)
    return re.sub(r"\s+", " ", text).strip()


def load_tweet_csv(path: str | Path) -> pd.DataFrame:
    """Load a labelled tweet CSV with tweet/text and label/target columns."""
    frame = pd.read_csv(path)
    lower = {str(c).strip().lower(): c for c in frame.columns}
    text_col = next((lower[k] for k in ("tweet", "text") if k in lower), None)
    label_col = next((lower[k] for k in ("label", "sentiment", "target") if k in lower), None)
    if text_col is None or label_col is None:
        raise ValueError("Expected text column ('tweet' or 'text') and label column ('label', 'sentiment' or 'target').")
    result = frame[[text_col, label_col]].rename(columns={text_col: "text", label_col: "label"}).copy()
    result["text"] = result["text"].fillna("").astype(str)
    result["label"] = pd.to_numeric(result["label"], errors="raise")
    result = result.dropna(subset=["label"])
    if result.empty:
        raise ValueError("The labelled dataset is empty.")
    return result


def load_sentiment140(path: str | Path) -> pd.DataFrame:
    """Load the original six-column Sentiment140 CSV (0=negative, 4=positive)."""
    frame = pd.read_csv(path, encoding="latin-1", header=None)
    if frame.shape[1] != 6:
        raise ValueError(f"Sentiment140 expects 6 columns; found {frame.shape[1]}.")
    frame.columns = ["label", "id", "date", "query", "user", "text"]
    result = frame[["text", "label"]].copy()
    result["label"] = result["label"].replace({4: 1, 0: 0})
    result = result[result["label"].isin([0, 1])]
    result["text"] = result["text"].fillna("").astype(str)
    if result.empty:
        raise ValueError("No supported Sentiment140 labels (0 or 4) were found.")
    return result


def build_models() -> dict[str, Pipeline]:
    """Return comparable text-classification pipelines."""
    features = TfidfVectorizer(
        preprocessor=preprocess_text,
        ngram_range=(1, 2),
        min_df=2,
        max_features=100_000,
        sublinear_tf=True,
    )
    return {
        "Logistic Regression": Pipeline([
            ("tfidf", features),
            ("classifier", LogisticRegression(max_iter=1500, class_weight="balanced", random_state=RANDOM_STATE)),
        ]),
        "Linear SVM": Pipeline([
            ("tfidf", TfidfVectorizer(preprocessor=preprocess_text, ngram_range=(1, 2), min_df=2, max_features=100_000, sublinear_tf=True)),
            ("classifier", LinearSVC(class_weight="balanced", random_state=RANDOM_STATE)),
        ]),
        "Multinomial Naive Bayes": Pipeline([
            ("tfidf", TfidfVectorizer(preprocessor=preprocess_text, ngram_range=(1, 2), min_df=2, max_features=100_000, sublinear_tf=True)),
            ("classifier", MultinomialNB()),
        ]),
    }


def evaluate_model(model: Pipeline, x_test: pd.Series, y_test: pd.Series) -> dict[str, Any]:
    predictions = model.predict(x_test)
    return {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision_weighted": float(precision_score(y_test, predictions, average="weighted", zero_division=0)),
        "recall_weighted": float(recall_score(y_test, predictions, average="weighted", zero_division=0)),
        "f1_weighted": float(f1_score(y_test, predictions, average="weighted", zero_division=0)),
        "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
        "classification_report": classification_report(y_test, predictions, zero_division=0, output_dict=True),
    }


def train_and_evaluate(
    data: pd.DataFrame, output_dir: str | Path = "models", test_size: float = 0.2
) -> tuple[pd.DataFrame, dict[str, Pipeline]]:
    """Train all baselines using one stratified holdout and save the best pipeline."""
    data = data[["text", "label"]].dropna().copy()
    data["text"] = data["text"].map(preprocess_text)
    data = data[data["text"].str.len() > 0]
    if data["label"].nunique() < 2:
        raise ValueError("At least two distinct sentiment classes are required.")
    counts = data["label"].value_counts()
    if counts.min() < 2:
        raise ValueError("Each sentiment class needs at least two rows for a stratified split.")
    x_train, x_test, y_train, y_test = train_test_split(
        data["text"], data["label"], test_size=test_size,
        random_state=RANDOM_STATE, stratify=data["label"],
    )
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    fitted: dict[str, Pipeline] = {}
    rows = []
    for name, model in build_models().items():
        model.fit(x_train, y_train)
        fitted[name] = model
        metrics = evaluate_model(model, x_test, y_test)
        rows.append({"model": name, **{k: metrics[k] for k in ("accuracy", "precision_weighted", "recall_weighted", "f1_weighted")}})
        safe_name = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
        joblib.dump(model, output / f"{safe_name}.joblib")
        with (output / f"{safe_name}_metrics.json").open("w", encoding="utf-8") as handle:
            json.dump(metrics, handle, indent=2)
    results = pd.DataFrame(rows).sort_values("f1_weighted", ascending=False).reset_index(drop=True)
    best_name = str(results.iloc[0]["model"])
    joblib.dump(fitted[best_name], output / "best_sentiment_pipeline.joblib")
    (output / "best_model.txt").write_text(best_name + "\n", encoding="utf-8")
    results.to_csv(output / "model_comparison.csv", index=False)
    return results, fitted


def predict_texts(model_path: str | Path, texts: list[str]) -> pd.DataFrame:
    """Load a saved sklearn pipeline and return labels and readable sentiment."""
    model = joblib.load(model_path)
    labels = model.predict(texts)
    return pd.DataFrame({
        "text": texts,
        "predicted_label": labels,
        "predicted_sentiment": [LABEL_MAP.get(int(label), str(label)) for label in labels],
    })


def main() -> None:
    parser = argparse.ArgumentParser(description="Train reproducible Twitter sentiment baselines.")
    parser.add_argument("--data", required=True, help="Path to labelled CSV.")
    parser.add_argument("--format", choices=("tweet", "sentiment140"), default="tweet")
    parser.add_argument("--output", default="models")
    args = parser.parse_args()
    data = load_tweet_csv(args.data) if args.format == "tweet" else load_sentiment140(args.data)
    results, _ = train_and_evaluate(data, args.output)
    print(results.to_string(index=False))
    print(f"\nSaved best model and reports under: {args.output}")


if __name__ == "__main__":
    main()
