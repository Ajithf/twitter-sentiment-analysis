# Real-data validation — 21 December 2026

AI-assisted portfolio maintenance ran the maintained TF-IDF pipeline against the original public source datasets. The original coursework notebook is preserved separately as historical work; its leakage-prone experiments are not presented as fresh benchmarks. No raw tweets, personal identifiers or trained model files are published.

The reviewer runner re-executed both full datasets on 21 December 2026, including the supplemental external tests, and every committed aggregate data-audit, model-comparison, validation, holdout and external-test file matched byte-for-byte. The updated source audits retain the prior pipeline hash and record the current code fingerprint. See [measured runtime and stage breakdown](RUNTIME.md) and the [reviewer run guide](../RUN_GUIDE.md).

## Dataset sources and fingerprints

| Dataset | Raw labelled rows | Clean rows | Holdout rows |
|---|---:|---:|---:|
| Analytics Vidhya racist/sexist tweet detection | 31,962 | 29,381 | 5,877 |
| Stanford Sentiment140 polarity | 1,600,000 | 1,523,155 | 304,631 |

- **Analytics Vidhya:** [Kaggle dataset mirror](https://www.kaggle.com/datasets/arkhoshghalb/twitter-sentiment-analysis-hatred-speech), originally provided by Analytics Vidhya. The data card describes label 0 as other/non-racist/non-sexist and label 1 as racist/sexist. Its licence field is unknown; no redistribution rights are asserted.
- **Sentiment140:** [original Stanford archive](https://cs.stanford.edu/people/alecmgo/trainingandtestdata.zip); Go, Bhayani and Huang, *Twitter Sentiment Classification using Distant Supervision* (Stanford CS224N, 2009). Original source labels 0 and 4 are mapped to 0 and 1 for negative/positive; source licensing/redistribution permission was not established. The archive SHA-256 matches the checksum documented by [Stanford NLP dataset metadata](https://huggingface.co/datasets/stanfordnlp/sentiment140/discussions/4/files).

Exact CSV fingerprints, class counts, missing-value checks, lengths, cleaning counts, software versions and pipeline source fingerprint are in [Analytics Vidhya source audit](kaggle_tweet/source_audit.json) and [Sentiment140 source audit](sentiment140/source_audit.json).

### Analytics Vidhya — verified model results

| Classifier | Validation accuracy | Validation weighted F1 | Validation macro F1 |
|---|---:|---:|---:|
| Linear SVM (selected) | 95.17% | 95.15% | 80.83% |
| Logistic Regression | 92.55% | 93.39% | 77.46% |
| Multinomial Naive Bayes | 93.83% | 91.37% | 56.97% |

The SVM was selected on validation weighted F1, refit on train plus validation, then evaluated on the 5,877-row held-out test: **95.85% accuracy, 95.78% weighted F1, 83.17% macro F1**. The minority class (racist/sexist) achieved 70.93% precision, 66.33% recall and 68.56% F1.

Confusion matrix (actual rows, predicted columns, labels 0/1):

| | Predicted 0 | Predicted 1 |
|---|---:|---:|
| Actual 0 | 5,367 | 109 |
| Actual 1 | 135 | 266 |

See [comparison](kaggle_tweet/model_comparison.csv), [validation metrics](kaggle_tweet/validation_metrics.json), [final test](kaggle_tweet/final_test_metrics.json). The exported model additionally performed inference on all 17,197 official unlabelled competition tweets. No accuracy is reported for that unlabelled test.

### Sentiment140 — verified model results

| Classifier | Validation accuracy | Validation weighted F1 | Validation macro F1 |
|---|---:|---:|---:|
| Logistic Regression (selected) | 81.88% | 81.87% | 81.87% |
| Linear SVM | 81.20% | 81.20% | 81.20% |
| Multinomial Naive Bayes | 79.94% | 79.94% | 79.94% |

Logistic Regression was selected on validation weighted F1, refit on train plus validation, then evaluated on the 304,631-row held-out test: **81.96% accuracy, 81.96% weighted F1 and 81.96% macro F1**. Negative-class recall was 80.88%; positive-class recall was 83.06%.

| | Predicted negative | Predicted positive |
|---|---:|---:|
| Actual negative | 123,933 | 29,292 |
| Actual positive | 25,650 | 125,756 |

See [comparison](sentiment140/model_comparison.csv), [validation metrics](sentiment140/validation_metrics.json), [final test](sentiment140/final_test_metrics.json).

**Separate manual test:** Stanford's 498-row hand-labelled test was filtered to 359 binary labels (139 neutral/other excluded), then six exact normalised overlaps with the entire training source were excluded. The 353 remaining examples gave **83.85% accuracy and 83.78% macro F1**; confusion matrix [[136, 39], [18, 160]]. See [external evaluation](sentiment140/external_test.json). This small binary-only check is separate from the large holdout; it is not a three-class evaluation.

## Reproduce both pipelines

Review the source terms, download and verify the dataset fingerprints, then run the following from the repository root with Python 3.12:

```bash
python -m pip install -r requirements-pipeline.txt
python scripts/download_datasets.py
python -m src.sentiment_analysis --data data/train_tweet.csv --format tweet --output models/kaggle_tweet
python -m src.sentiment_analysis --data data/training.1600000.processed.noemoticon.csv --format sentiment140 --output models/sentiment140
python scripts/audit_datasets.py
python scripts/validate_external_tests.py
python -m pytest -q
```

The large Sentiment140 run can take many minutes; the existing aggregate results can be read immediately. The raw CSVs and newly trained models are excluded from Git; the model is recreated locally on execution. Only aggregate reports are committed.

## Validation and ethics

Training, validation and test partitions are stratified from unique normalised texts; conflicting text labels are dropped and the pipeline explicitly checks no identical normalised text crosses the partitions. TF-IDF is fit on training data, validation weighted F1 selects the model, then only the selected model is refit and evaluated on held-out data. Exact-text disjointness does not guarantee author, semantic or temporal independence. Sentiment140 source labels are weak labels derived from emoticons, and the other dataset's definition of racist/sexist speech is limited to its labelling process. Scores do not imply fair or production-ready moderation or valid three-class sentiment classification. The original group's authorship and the AI-assisted maintenance notice are preserved.
