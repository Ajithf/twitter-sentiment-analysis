# Real-Dataset Reproduction Guide

**Project owner:** Ajith Francis Santhiyagu  
**Last updated:** 21 December 2026

This guide separates automated code checks from actual model validation on the source datasets. The GitHub Actions tests use small synthetic data; they do not train on the original CSV files.

## 1. Files to provide locally

Create a `data/` folder at the repository root. Place the following authorised CSV files there:

| File | Purpose | Expected structure |
|---|---|---|
| `train_tweet.csv` | Binary racist/sexist tweet detection | `tweet`, `label`; label 0 = other, 1 = racist/sexist |
| `test_tweets.csv` | Unlabelled Kaggle competition test tweets | `id`, `tweet`; no target column |
| `training.1600000.processed.noemoticon.csv` | Sentiment140 polarity classification | Six columns, no header; source label 0 = negative, 4 = positive |

These are different tasks. Do not mix the labels or report them as one neutral/negative/positive task. The model pipeline trains on the labelled CSV; it does not use `test_tweets.csv` as a labelled validation set.

Do not commit personal copies of datasets unless the dataset licence explicitly permits redistribution.

## 2. Environment and tests

From the repository root:

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements-pipeline.txt
pytest -q
python -m compileall -q src tests
```

Expected result: the automated test suite passes and source compilation completes. These tests validate code paths only.

## 3. Train the Kaggle-style racist/sexist classifier

```bash
python -m src.sentiment_analysis --data data/train_tweet.csv --format tweet --output models/kaggle_tweet
```

Review and preserve:
- `models/kaggle_tweet/data_audit.json`
- `models/kaggle_tweet/model_comparison.csv`
- `models/kaggle_tweet/validation_metrics.json`
- `models/kaggle_tweet/final_test_metrics.json`
- `models/kaggle_tweet/best_sentiment_pipeline.joblib`

Interpret the test metrics as racist/sexist detection (not sentiment polarity). Report accuracy with precision, recall, weighted F1, macro-F1 and the confusion matrix. For this imbalanced task, do not rely on accuracy alone.

## 4. Train the Sentiment140 polarity classifier

```bash
python -m src.sentiment_analysis --data data/training.1600000.processed.noemoticon.csv --format sentiment140 --output models/sentiment140
```

Review and preserve the same five output files in `models/sentiment140/`. The loader converts original labels 0 and 4 to 0 and 1 for modelling; describe the classes as negative and positive.

## 5. Important methodological limitations

- Identical normalised text is deduplicated, conflicting labels are excluded, and text disjointness is checked across splits; near-duplicates and shared authors may still cause leakage.
- The pipeline selects a model on a validation partition, refits the selected model on training plus validation, and only then evaluates once on the untouched test set.
- The current baseline uses one stratified random split. It is not time-based evaluation or production validation.
- The Kaggle-style test file has no labels; do not calculate test accuracy from it. It is suitable for competition-style predictions only when you have the relevant submission requirements.
- Report the dataset source, licence, row count, class distribution, split seed and class definitions with every result.
- Do not present the historical scores copied from the old notebook as results from this pipeline.

## 6. Evidence to attach to your portfolio

Save the command output, the five model artefacts/reports listed above, package versions, dataset source/licence information, and a short explanation of what you personally changed or implemented. Keep the original group-project acknowledgements and clearly label the supplementary pipeline as AI-assisted portfolio maintenance unless you independently rewrite and understand it.
