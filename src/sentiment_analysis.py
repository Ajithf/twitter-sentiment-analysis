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
from time import perf_counter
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
    if not result["label"].isin([0, 1]).all():
        raise ValueError("Tweet CSV labels must be binary 0 or 1.")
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
    result = result.dropna(subset=["label"])
    if not result["label"].isin([0, 4]).all():
        raise ValueError("Original Sentiment140 labels must be 0 or 4.")
    result["label"] = result["label"].replace({4: 1, 0: 0})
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
        "f1_macro": float(f1_score(y_test, predictions, average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
        "classification_report": classification_report(y_test, predictions, zero_division=0, output_dict=True),
    }


def clean_training_data(data: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Remove empty text, exact normalised duplicates and conflicting labels.

    Identical normalised text must not cross dataset partitions. Conflicting
    labels for the same text are excluded rather than arbitrarily resolved.
    """
    original = len(data)
    data = data[["text", "label"]].dropna().copy()
    data["label"] = pd.to_numeric(data["label"], errors="raise")
    if not data["label"].isin([0, 1]).all():
        raise ValueError("Training labels must be binary 0 or 1.")
    data["text"] = data["text"].map(preprocess_text)
    data = data[data["text"].str.len() > 0].copy()
    empty_or_missing = original - len(data)
    contradictory = data.groupby("text")["label"].transform("nunique").gt(1)
    conflicting_rows = int(contradictory.sum())
    data = data.loc[~contradictory]
    duplicate_rows = int(data.duplicated(subset="text").sum())
    data = data.drop_duplicates(subset="text").copy()
    return data, {
        "original_rows": original,
        "empty_or_missing_rows_removed": empty_or_missing,
        "conflicting_label_rows_removed": conflicting_rows,
        "duplicate_rows_removed": duplicate_rows,
        "clean_rows": len(data),
    }


def train_and_evaluate(
    data: pd.DataFrame,
    output_dir: str | Path = "models",
    test_size: float = 0.2,
    validation_fraction: float = 0.2,
) -> tuple[pd.DataFrame, dict[str, Pipeline]]:
    """Select on validation data, refit the winner, and evaluate once on a holdout test set."""
    if not 0 < test_size < 1 or not 0 < validation_fraction < 1:
        raise ValueError("test_size and validation_fraction must be between 0 and 1.")

    print("Cleaning and splitting labelled data...", flush=True)
    data, data_audit = clean_training_data(data)
    if data["label"].nunique() < 2:
        raise ValueError("At least two distinct sentiment classes are required.")
    counts = data["label"].value_counts()
    if counts.min() < 5:
        raise ValueError("Each sentiment class needs at least five rows for stratified train/validation/test splits.")

    x_train_val, x_test, y_train_val, y_test = train_test_split(
        data["text"], data["label"], test_size=test_size,
        random_state=RANDOM_STATE, stratify=data["label"],
    )
    x_train, x_validation, y_train, y_validation = train_test_split(
        x_train_val, y_train_val, test_size=validation_fraction,
        random_state=RANDOM_STATE, stratify=y_train_val,
    )

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if (set(x_train) & set(x_validation) or set(x_train) & set(x_test)
            or set(x_validation) & set(x_test)):
        raise RuntimeError("Identical normalised text crosses evaluation splits.")
    data_audit.update(train_rows=len(x_train), validation_rows=len(x_validation),
                      test_rows=len(x_test))
    (output / "data_audit.json").write_text(
        json.dumps(data_audit, indent=2) + "\n", encoding="utf-8"
    )
    fitted: dict[str, Pipeline] = {}
    rows = []
    validation_metrics: dict[str, dict[str, Any]] = {}

    for name, model in build_models().items():
        started = perf_counter()
        print(f"Fitting and validating {name}...", flush=True)
        model.fit(x_train, y_train)
        fitted[name] = model
        metrics = evaluate_model(model, x_validation, y_validation)
        validation_metrics[name] = metrics
        print(f"{name} validation completed in {perf_counter() - started:.2f}s", flush=True)
        rows.append({
            "model": name,
            "validation_accuracy": metrics["accuracy"],
            "validation_precision_weighted": metrics["precision_weighted"],
            "validation_recall_weighted": metrics["recall_weighted"],
            "validation_f1_weighted": metrics["f1_weighted"],
            "validation_f1_macro": metrics["f1_macro"],
        })

    # Model selection uses validation scores only; the test set remains untouched.
    results = pd.DataFrame(rows).sort_values(
        ["validation_f1_weighted", "validation_f1_macro"],
        ascending=False,
    ).reset_index(drop=True)
    best_name = str(results.iloc[0]["model"])
    best_model = fitted[best_name]

    # Refit only the selected model on train + validation before the final test.
    x_train_final = pd.concat([x_train, x_validation])
    y_train_final = pd.concat([y_train, y_validation])
    print(f"Refitting selected model ({best_name}) and evaluating holdout...", flush=True)
    started = perf_counter()
    best_model.fit(x_train_final, y_train_final)
    test_metrics = evaluate_model(best_model, x_test, y_test)
    print(f"Final evaluation completed in {perf_counter() - started:.2f}s", flush=True)

    results["selected_for_final_test"] = results["model"].eq(best_name)
    results.to_csv(output / "model_comparison.csv", index=False)
    with (output / "validation_metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(validation_metrics, handle, indent=2)
    with (output / "final_test_metrics.json").open("w", encoding="utf-8") as handle:
        json.dump({"selected_model": best_name, **test_metrics}, handle, indent=2)

    joblib.dump(best_model, output / "best_sentiment_pipeline.joblib")
    (output / "best_model.txt").write_text(best_name + "\n", encoding="utf-8")
    return results, fitted


def predict_texts(
    model_path: str | Path,
    texts: list[str],
    label_names: dict[Any, str] | None = None,
) -> pd.DataFrame:
    """Load a saved pipeline and return model labels with caller-defined class names.

    Class meanings depend on the dataset:
    - Kaggle-style racist/sexist tweet dataset: 0=other, 1=racist/sexist.
    - Sentiment140 after loading: 0=negative, 1=positive.
    Pass the appropriate label_names mapping so predictions are not mislabelled.
    """
    model = joblib.load(model_path)
    labels = model.predict(texts)
    readable = [
        label_names.get(label.item() if hasattr(label, "item") else label, str(label))
        if label_names is not None else str(label)
        for label in labels
    ]
    return pd.DataFrame({
        "text": texts,
        "predicted_label": labels,
        "predicted_class": readable,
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
    # Persist the canonical module path in joblib pipelines, not __main__.
    from src.sentiment_analysis import main as canonical_main
    canonical_main()
