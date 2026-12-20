# Project Contribution and Provenance Audit

**Repository:** [Ajithf/twitter-sentiment-analysis](https://github.com/Ajithf/twitter-sentiment-analysis)  
**Portfolio owner:** [Ajithf](https://github.com/Ajithf) — Ajith Francis Santhiyagu  
**Audit updated:** 20 December 2026

This note separates repository ownership, the supplied group-project material, recorded notebook outputs, and subsequent portfolio engineering work. It is intended to make the project's history understandable and avoid overstating individual authorship or validation.

## 1. Why another GitHub account appears in the notebook metadata

The supplied original notebook contains this Google Colab metadata field:

`metadata.colab.provenance[0].file_id`

Its value points to:

`https://github.com/roshank1605A04/Twitter-Sentiment-Analysis/blob/master/Twitter_Sentiment.ipynb`

The recorded provenance timestamp is **16 August 2023, 18:33:21 UTC**.

This is an external notebook provenance pointer stored in the Colab metadata. It is not the owner field of this repository, does not change the owner of `Ajithf/twitter-sentiment-analysis`, and does not establish that the external account is a current group member. It should not be hidden or described as proof of either person's authorship. The full source history and required academic attribution should be checked against the original group coursework records.

## 2. Evidence in the supplied notebook files

Two notebook files were available in the supplied materials:

- `Twitter_Sentiment_Analysis_Ajith_Francis_Santhiyagu.ipynb`
- `twitter_sentiment_analysis.ipynb`

The two files contain the same **56 original code-cell source texts**. The first file has no saved code execution counts or outputs. The second, executed copy has execution counts for **51 of 56** code cells and saved outputs in 39 cells. Some later model and interactive prediction cells are not recorded as executed. One saved Logistic Regression run contains a convergence warning.

The second copy includes historical validation outputs for the Kaggle-style dataset (31,962 training rows; 7,991 validation rows):

| Original experiment | Validation accuracy | F1-score |
|---|---:|---:|
| Random Forest | 95.28% | 0.6180 |
| Logistic Regression | 94.17% | 0.5934 |
| Decision Tree | 93.12% | 0.5355 |
| XGBoost | 95.56% | 0.5749 |

These figures are copied from saved notebook outputs. They are not results from a fresh run in this repository and are not production benchmarks.

## 3. Technical issues identified in the supplied notebook

1. The notebook mounts Google Drive and uses machine-specific paths. The repository notebook now documents local `data/` paths.
2. In the original Bag-of-Words experiment, the vectorizer is fitted separately on the test tweets. This produces a different vocabulary rather than applying the training vocabulary to test data. The subsequent transformed test matrix is not a valid aligned input for that fitted model.
3. Text preprocessing loops use hard-coded row counts (31,962 and 17,197) instead of deriving the number of rows from the loaded data.
4. Bag-of-Words data is converted to dense arrays before `StandardScaler`; this is memory-heavy for larger text datasets.
5. The Sentiment140 section creates validation and test partitions but does not report their performance in the saved outputs.
6. The datasets use different label encodings. The Kaggle-style file uses 0/1; Sentiment140 uses 0/4. They should be handled as separate experiments.

## 4. Portfolio engineering additions made on 20 December 2026

The following files and workflow were added or revised as a separate, AI-assisted portfolio-maintenance effort. They should not be presented as original work from the earlier group submission:

- `src/sentiment_analysis.py`: a separate TF-IDF and scikit-learn Pipeline implementation with dataset loaders for the two documented CSV formats.
- `tests/test_sentiment_analysis.py`: automated checks for preprocessing, data loading, model construction, training, model selection and inference.
- `.github/workflows/quality-checks.yml`: an automated test and compile workflow.
- Updated notebook, README, dependencies and `.gitignore`.
- Updated GitHub profile README to link to the published project.

The portfolio pipeline compares Logistic Regression, Linear SVM and Multinomial Naive Bayes. Model choice is made on a validation partition; the chosen model is refitted on training plus validation data; the final test partition is kept separate for final evaluation. The pipeline saves validation comparisons, final test metrics and a complete fitted inference pipeline.

**AI-assisted development disclosure:** these additions were prepared with AI assistance through the connected GitHub account. The GitHub commits appear under the connected account identity. That commit identity records where the changes were committed; it is not independent evidence that every line was personally authored by the account owner. Review, understand, adapt and be ready to explain these additions before using them as evidence of individual coding ability. Follow any university rules on AI assistance and disclosure.

## 5. Current verification status

- Latest GitHub Actions workflow on the current main branch: **passed**.
- Unit tests: **6 passed** on a small synthetic sample dataset.
- Python source compilation: **passed**.
- Full Kaggle-style dataset training: **not yet independently rerun**.
- Full Sentiment140 training: **not yet independently rerun**.
- Performance metrics for the new TF-IDF pipeline: **not available until the real authorised CSV is supplied and the pipeline is run**.
- Dataset files and trained model binaries are not committed to the public repository.

A passing unit-test workflow confirms the tested code paths on synthetic data. It does not prove that the full historical notebook runs end-to-end or that a model performs well on real tweets.

## 6. What is needed to make the individual contribution clear

Before presenting the original group project as an individual achievement, confirm:

- the names of all group members;
- which parts of the coursework were personally completed by Ajith;
- which parts were completed by other group members;
- the dataset source and licence or permitted-use terms;
- any source-code or notebook attribution required by the course.

Do not invent contributor names, claim sole authorship of group work, or quote performance numbers without identifying the dataset, split and source of the result.
