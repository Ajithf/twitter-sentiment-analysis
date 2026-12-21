# Run guide — Twitter Sentiment Analysis

**Portfolio contributor:** Ajith Francis Santhiyagu (group project) · **Python 3.12** · **Updated:** 21 December 2026

## Choose what you want to run

| Mode | Requires installation? | Requires original data? | Output |
|---|---|---|---|
| View saved results | Python only | No | Both previously validated real-data scores |
| Quick demo | Pipeline dependencies | No | Fresh synthetic evaluation and example predictions |
| Full reproduction | Pipeline dependencies | Yes | Actual train/validation/test metrics, local fitted model |
| Predict a text | Pipeline dependencies | Locally trained model | A new educational prediction |

The [real-data report](results/README.md) can be viewed directly on GitHub, without Python or dataset downloads. The maintained pipeline is the supported run path; the original group notebook is archival.

## 1. Clone and set up

Install Git and Python 3.12, then open a terminal.

```bash
git clone https://github.com/Ajithf/twitter-sentiment-analysis.git
cd twitter-sentiment-analysis
python --version
python -m venv .venv
```

If `python` is not defined, use `python3.12` on macOS/Linux or `py -3.12` on Windows for initial setup. Activate the environment:

- Windows PowerShell: `.venv\Scripts\Activate.ps1`
- Windows Command Prompt: `.venv\Scripts\activate.bat`
- macOS/Linux: `source .venv/bin/activate`

If PowerShell blocks activation, use Command Prompt or the virtual environment's Python executable directly; no security-policy changes are needed.

## 2. Immediate output (no dataset or packages)

```bash
python scripts/run_project.py results
```

Expected terminal output includes:

```text
SAVED REAL-DATA RESULTS (21 December 2026; no new training)
Analytics Vidhya racist/sexist detection: Linear SVM; accuracy=95.85%; macro-F1=83.17%
Sentiment140 negative/positive polarity: Logistic Regression; accuracy=81.96%; macro-F1=81.96%
Completed results in ...s.
```

## 3. Run the demo and tests (no dataset)

```bash
python -m pip install -r requirements-pipeline.txt
python scripts/run_project.py demo
python -m pytest -q
```

The demo creates 60 synthetic labelled messages, compares all three classifiers, selects one using validation data, refits and predicts two original example sentences. It writes reports, a local model and elapsed time to `models/reviewer_demo/`. The synthetic score is deliberately **not** a claim about real Twitter data.

## 4. Full real-data reproduction

Review the [source terms and validation evidence](results/README.md) first. The datasets and model artefacts are kept locally and excluded from Git. These are two distinct binary tasks, not a three-class classifier.

**Smaller Analytics Vidhya dataset (31,962 labelled tweets)**

```bash
python scripts/download_datasets.py --dataset tweet
python scripts/run_project.py full --dataset tweet
```

Expected model: Linear SVM; 95.85% held-out accuracy and 83.17% macro-F1. Output: `models/kaggle_tweet/`.

**Larger Sentiment140 dataset (1,600,000 labelled tweets; approximately 239 MB extracted training CSV)**

```bash
python scripts/download_datasets.py --dataset sentiment140
python scripts/run_project.py full --dataset sentiment140
```

Expected model: Logistic Regression; 81.96% held-out accuracy and 81.96% macro-F1. Output: `models/sentiment140/`.

To reproduce both:

```bash
python scripts/download_datasets.py
python scripts/run_project.py full --dataset all
python scripts/validate_external_tests.py
```

The full entry point verifies the training CSV's SHA-256, reports progress and elapsed time for each candidate and final fit, and writes `data_audit.json`, `model_comparison.csv`, `validation_metrics.json`, `final_test_metrics.json`, `best_sentiment_pipeline.joblib` and `runtime.json`. The separate external-test command performs additional inference/evaluation with the local fitted models; the unlabelled competition file has no accuracy result.

## 5. Predict new text after training

```bash
python scripts/run_project.py predict --dataset sentiment140 --text "I had a wonderful day"
```

This loads only the model trained locally for that dataset; it is much faster than retraining. The output includes a predicted class (Negative or Positive). For `--dataset tweet`, the classes instead represent Other/non-target or Racist/sexist. These predictions are not verified judgments about a person or a production moderation service. Only load joblib artefacts you generated and trust, because loading untrusted serialized models can execute code.

## 6. Run time and hardware

See [measured runtime](results/RUNTIME.md) for the dated CPU benchmark. Installation, downloads and external-test evaluation add time and depend on internet access. Sentiment140 is considerably heavier than the quick demo or smaller dataset; allow several minutes or longer on a laptop and preferably use a machine with 16 GB RAM for headroom. There is no GPU requirement for these CPU-based models.

## 7. Troubleshooting

| Symptom | Action |
|---|---|
| Python not recognised | Install Python 3.12 and activate the virtual environment. |
| Missing module | Run `python -m pip install -r requirements-pipeline.txt`. |
| Dataset missing | Run the documented source downloader for the requested task. |
| Download fails / fingerprint mismatch | Check internet and source availability/terms; verify the exact source version. Never bypass checksum verification. |
| Training appears slow | Wait for the next model-stage completion; start with the smaller dataset if needed. |
| Out of memory | Close other programs or use the smaller dataset/demo and more RAM for Sentiment140. |
| Model not found / older serialized model cannot load | Complete full training with the current code for the selected dataset to regenerate it. |
| Different scores | Verify input fingerprint, dependency versions and fixed seed. Report differences rather than changing the test split to force a match. |

The reviewer run commands, progress output and portability improvements are AI-assisted portfolio maintenance. Group-project source attribution and historical limitations are retained. These workflows do not establish production accuracy or guarantee error-free execution on every environment.
