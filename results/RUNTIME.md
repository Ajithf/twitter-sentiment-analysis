# Reviewer execution benchmark — 21 December 2026

Measured on a Linux x86-64 CPU environment (AMD EPYC 9V74 processor; 9 visible logical CPUs; approximately 9.7 GiB visible RAM), Python 3.12.16, NumPy 2.3.5, pandas 2.2.3 and scikit-learn 1.8.0. BLAS/OpenMP thread settings were capped at 2. These are observed wall-clock timings, not guarantees. They exclude cloning, dependency installation, source download and interpreter startup before the script timer. The full runs include fingerprint verification, cleaning, splitting, model fitting, evaluation and saving results.

| Command | Data | Measured execution |
|---|---|---:|
| `python scripts/run_project.py results` | Committed aggregate results | Under 1 second |
| `python scripts/run_project.py demo` | 60 synthetic messages | 2.14 seconds |
| `python scripts/run_project.py full --dataset tweet` | 31,962 original labelled records | 13.14 seconds |
| `python scripts/run_project.py full --dataset sentiment140` | 1,600,000 original labelled records | 572.92 seconds (~9.5 minutes) |
| `python scripts/run_project.py predict --dataset sentiment140 --text "I had a wonderful day"` | One original example after training | 2.84 seconds (includes model load and dependency imports) |

Both original-data runs exactly reproduced the previously published data audit, validation/model comparison, final test metrics and separate external aggregate results. The latest runner also verified fresh local model inference. The quick-demo results are synthetic and not evidence of real performance.

## Sentiment140 timing stages

| Stage | Observed time |
|---|---:|
| Logistic Regression validation | 99.55 s |
| Linear SVM validation | 182.97 s |
| Multinomial Naive Bayes validation | 104.77 s |
| Final evaluation | 140.51 s |

The full total includes dataset loading, cleanup, and saving reports in addition to these stages. External-test validation is a separate optional command and its time is not included. The full command with `--dataset all` runs the two datasets sequentially and records elapsed time per dataset. On another computer, runtime can differ substantially.

A successful demo or full run saves `runtime.json` in the relevant ignored local `models/` subfolder. The user-facing run guide and serialized-model portability/progress improvements are AI-assisted maintenance.

See [run instructions](../RUN_GUIDE.md), [real-data validation](README.md), and the dataset-specific source audit files.
