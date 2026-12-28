# Twitter Sentiment Analysis

**Group project — individual portfolio contributor: Ajith Francis Santhiyagu.**

This repository presents the supplied group-project notebook and a separately maintained, reproducible baseline pipeline. The original coursework notebook contains two separate tasks: (1) the Kaggle-style `train_tweet.csv` data is racist/sexist tweet detection, where label 0 means other/non-target and label 1 means racist/sexist; (2) the separate Sentiment140 CSV is polarity classification, where 0 means negative and 4 means positive. These are not one three-class sentiment task. This repository does **not** claim that Ajith was the sole author of the original group work. The full group-member list should be added only after it is confirmed from the coursework records.

## Start here — run the project

From a cloned repository with Python 3.12:

```bash
python scripts/run_project.py results
```

This prints the committed real-data metrics immediately, without datasets or extra packages. To compute fresh synthetic evaluation and example predictions:

```bash
python -m pip install -r requirements-pipeline.txt
python scripts/run_project.py demo
```

See the **[step-by-step run guide](RUN_GUIDE.md)** for cloning, setup, full real-data training, predicting new text, expected output, troubleshooting and **[measured runtime](results/RUNTIME.md)**. Synthetic demo metrics are not real-data performance.

## Real-data validation — 21 December 2026

The maintained TF-IDF pipeline was run on source datasets, not merely synthetic fixtures. Exact dataset fingerprints, cleaning counts, validation comparisons and held-out metrics are published in [the real-data report](results/README.md). The original group notebook remains archival.

| Dataset / task | Best model | Holdout accuracy | Macro-F1 |
|---|---|---:|---:|
| Analytics Vidhya racist/sexist detection (5,877 test rows) | Linear SVM | 95.85% | 83.17% |
| Sentiment140 negative/positive polarity (304,631 test rows) | Logistic Regression | 81.96% | 81.96% |

Both datasets were trained and evaluated with all three candidate models and validation-only selection. Source tweets and trained models remain local; results are aggregate only.

## What the original notebook explored

- Exploratory analysis of tweet labels, text length and word frequencies
- Word clouds and hashtag-frequency visualisations
- Tokenisation, stop-word removal and stemming
- Bag-of-Words features and Word2Vec exploration
- Experiments with Random Forest, Logistic Regression, Decision Tree, SVM and XGBoost on the Kaggle-style racist/sexist detection task
- A separate Sentiment140 experiment for negative/positive polarity
- A basic example of predicting a class for a user-entered tweet

## Historical results recorded in the supplied notebook

A second executed copy of the supplied notebook found in the uploaded materials has the same 56 original code-cell sources. In that copy, 51 of 56 code cells have an execution count and 39 contain saved outputs. Those outputs include a 25% validation split of the Kaggle-style racist/sexist tweet detection data: 31,962 rows in the source training file, with 7,991 rows in the validation partition (label 0 = other; label 1 = racist/sexist). These figures are **historical notebook outputs**, not results from the newer TF-IDF pipeline and not a fresh rerun of the current GitHub notebook.

| Original experiment | Validation accuracy | F1-score |
|---|---:|---:|
| Random Forest | 95.28% | 0.6180 |
| Logistic Regression | 94.17% | 0.5934 |
| Decision Tree | 93.12% | 0.5355 |
| XGBoost | 95.56% | 0.5749 |

These values are recorded in the separate saved execution copy. Some later model/inference cells do not have execution counts, and the Logistic Regression output includes a convergence warning. Do not present the table as an independent reproduction or production benchmark. The notebook committed to this GitHub repository has not itself been executed: its code cells currently have no saved execution counts or outputs.

## Quick start

Use Python 3.12 for the maintained TF-IDF pipeline. Install its focused dependencies and run the synthetic tests:

```bash
python -m pip install -r requirements-pipeline.txt
python -m pytest -q
python scripts/download_datasets.py
```

The download helper verifies source checksums and retains the CSVs locally. The original research notebook has additional requirements listed in `requirements.txt`. Source CSVs remain local in `data/`.

## Reproducible training pipeline

The maintained code in `src/sentiment_analysis.py` provides a clean baseline using scikit-learn Pipelines. Each model fits its own TF-IDF vocabulary on training data and reuses that same fitted transformation for validation and inference. This avoids the original notebook's separate train/test vectorizer problem. Prediction display labels are now supplied explicitly for the selected dataset, rather than automatically interpreting every binary label as negative/positive sentiment.

It compares:
- Logistic Regression
- Linear SVM
- Multinomial Naive Bayes

Before stratified training, validation and final test partitioning, the pipeline drops missing/empty text, repeated normalised text, and rows whose identical normalised text has conflicting labels. It records aggregate counts in `data_audit.json` and checks that normalised text is disjoint across partitions. This mitigates exact-text leakage, not every kind of semantic or author overlap. Model selection is performed on validation weighted F1 (with macro-F1 also reported), never on final test scores.

### Supported dataset formats

**Kaggle-style CSV** with `tweet` and `label` columns (0 = other/non-racist/non-sexist; 1 = racist/sexist):

```bash
python -m src.sentiment_analysis --data data/train_tweet.csv --format tweet --output models/kaggle_tweet
```

**Original six-column Sentiment140 CSV** (labels 0 and 4):

```bash
python -m src.sentiment_analysis --data data/training.1600000.processed.noemoticon.csv --format sentiment140 --output models/sentiment140
```

Install dependencies and run the tests:

```bash
python -m pip install -r requirements-pipeline.txt
python -m pytest -q
```

A prior GitHub Actions check passed 7 unit tests and Python source compilation (20 December 2026): [workflow run 50679583485](https://github.com/Ajithf/twitter-sentiment-analysis/actions/runs/50679583485). The expanded suite (14 tests passed locally on 21 December 2026) additionally checks duplicate/conflicting-text handling, invalid source labels, verified downloads, source-evidence consistency, protection of existing local files and cross-process loading of CLI-trained models. The reviewer entry point is also exercised in CI. [Current workflow status](https://github.com/Ajithf/twitter-sentiment-analysis/actions/workflows/quality-checks.yml). These automated checks use synthetic test data; they do not reproduce model performance on the original CSV datasets. Separate real-data runs are documented in [aggregate results](results/README.md); the CSV files are not committed. Generated models and local reports go to `models/` and are ignored; only aggregate verified reports are checked in.

## Dependency security

See [dependency security status](SECURITY.md). The supported TF-IDF pipeline uses a lightweight environment; the archival notebook has a broader dependency set. The supported TF-IDF pipeline and optional archival notebook dependencies have separate audit workflows, with both statuses reported alongside functional CI checks.

## Known limitations in the original notebook

- It uses machine-specific Google Drive paths; the portfolio notebook now documents a local `data/` folder.
- One Bag-of-Words experiment fits a separate vectorizer to the test tweets instead of transforming them with the training-fitted vectorizer. Its test features therefore cannot be treated as a valid aligned prediction matrix.
- The original preprocessing loops use hard-coded row counts rather than the actual dataset lengths.
- A StandardScaler is applied to dense Bag-of-Words arrays; a sparse-friendly text pipeline is more suitable.
- The Sentiment140 section creates validation and test partitions but does not report their evaluation metrics in the saved notebook outputs.
- The supplied datasets use different target meanings as well as different encodings. The Kaggle-style 31,962-row file is racist/sexist tweet detection (0 = other; 1 = racist/sexist). Sentiment140 is negative/positive polarity detection (0/4 in its source file, normalised to 0/1 by the loader). These are separate tasks and neither should be described as a neutral/negative/positive three-class dataset.

## Licence and modification notice

The supplied notebook contains code matching the linked public source notebook, which is published under **GNU GPL version 3**. This repository includes a copy of that licence in [LICENSE](LICENSE). The portfolio copy was modified on **20–21 December 2026** for local data paths, explicit group-project and source attribution, a reproducible supplementary TF-IDF pipeline, automated tests, reviewer run modes, elapsed-time reporting, canonical model serialization and documentation. These later portfolio-maintenance changes were prepared with AI assistance; they are not represented as original work from the earlier group submission. Retain the licence and source notices when sharing or modifying covered material.

## Real-data reproduction

Follow [REAL_DATA_REPRODUCTION.md](REAL_DATA_REPRODUCTION.md) for the exact CSV files, training commands, output files and evidence to preserve.

## Data setup

The source notebook expects these files, which are intentionally excluded from Git:

- `train_tweet.csv`
- `test_tweets.csv`
- `training.1600000.processed.noemoticon.csv`

Review the data-source terms, then run `python scripts/download_datasets.py` to download and verify both datasets locally (including their test files). Do not publish datasets or trained model artefacts unless permitted.

## Attribution and provenance

The supplied original Colab notebook contains an external provenance pointer recorded on 16 August 2023. The old `roshank1605A04` URL now redirects to the public repository [sharmaroshan/Twitter-Sentiment-Analysis](https://github.com/sharmaroshan/Twitter-Sentiment-Analysis), and the notebook source is available [here](https://github.com/sharmaroshan/Twitter-Sentiment-Analysis/blob/master/Twitter_Sentiment.ipynb). The source notebook history includes a 31 March 2019 commit credited to Roshan Sharma.

This is source lineage, not ownership of this portfolio repository. A separate saved executed copy also records a Colab display name for most cell runs; those metadata are not proof that Ajith personally executed the notebook or that the named account is a group member. The detailed source comparison, execution evidence and attribution limits are documented in [CONTRIBUTION_AND_PROVENANCE.md](CONTRIBUTION_AND_PROVENANCE.md).

The referenced source repository publishes the notebook under GNU GPL version 3. A copy is included in this repository's [LICENSE](LICENSE) file. Keep the source acknowledgement and licence notices when redistributing adapted material, and confirm the original group's role allocation and any academic citation requirements before submission.
 
**Portfolio repository owner:** [Ajithf](https://github.com/Ajithf)  
**Portfolio contributor named for this group project:** Ajith Francis Santhiyagu.

---

*Educational portfolio project. The committed aggregate results document the maintained pipeline's fixed splits; they are not production-validation evidence.*
