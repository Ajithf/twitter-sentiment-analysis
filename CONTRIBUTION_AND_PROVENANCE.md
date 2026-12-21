# Project Contribution and Provenance Audit

**Repository:** [Ajithf/twitter-sentiment-analysis](https://github.com/Ajithf/twitter-sentiment-analysis)  
**Portfolio owner:** [Ajithf](https://github.com/Ajithf) — Ajith Francis Santhiyagu  
**Audit updated:** 20–21 December 2026

This note separates repository ownership, the supplied group-project material, recorded notebook outputs, and subsequent portfolio engineering work. It is intended to make the project's history understandable and avoid overstating individual authorship or validation.

> **Validation follow-up (21 December 2026):** The maintained AI-assisted TF-IDF pipeline was executed on both public source datasets. Full aggregate results and source fingerprints are in [results/README.md](results/README.md). These are new maintenance results and do not establish original group-member authorship or independently reproduce every historical notebook experiment.

## 1. Why another GitHub account appears in the notebook metadata

The supplied original notebook contains this Google Colab metadata field:

`metadata.colab.provenance[0].file_id`

Its value points to:

`https://github.com/roshank1605A04/Twitter-Sentiment-Analysis/blob/master/Twitter_Sentiment.ipynb`

The recorded provenance timestamp is **16 August 2023, 18:33:21 UTC**. The old URL currently redirects to the public repository [sharmaroshan/Twitter-Sentiment-Analysis](https://github.com/sharmaroshan/Twitter-Sentiment-Analysis), whose current owner is the GitHub account `sharmaroshan`. Its notebook history contains a commit dated **31 March 2019** credited to **Roshan Sharma**. The public README describes a related NLP exercise classifying racist/sexist tweets versus other tweets.

This is an external source/provenance reference embedded in the supplied notebook, not the owner field of this repository. Your portfolio repository is `Ajithf/twitter-sentiment-analysis`, owned by `Ajithf`; the external account does not own or control your repository. The external source is part of the notebook's visible provenance and should be acknowledged where required. The full source history, permissions and required academic citation should be checked against the original group coursework records. Do not remove or conceal the source reference merely to make the project appear wholly original. The referenced source repository includes a GNU General Public License version 3 (`GPL-3.0`) licence. A copy of that licence is now included as `LICENSE` in this portfolio repository. Treat the notebook material with the upstream licence and keep source and modification notices when redistributing; confirm with the university whether the project's use and attribution meet its academic rules.

## 2. Evidence in the supplied notebook files

The public notebook referenced above is a separate source repository. An exact-text comparison of the supplied 56-code-cell notebook against the linked public notebook found **20 code-cell source texts that match exactly**, including **13 at the same cell position**. This confirms substantial code overlap consistent with the embedded provenance pointer; it should be treated as adapted/source-derived group work, not described as an entirely original notebook written from scratch by Ajith. The comparison does not establish that every part of the group submission came from that one source, the direction of each adaptation, or which group member adapted each section. Acknowledge the source where required and check university rules before using this notebook as evidence of individual originality.

Two notebook files were available in the supplied materials:

- `Twitter_Sentiment_Analysis_Ajith_Francis_Santhiyagu.ipynb`
- `twitter_sentiment_analysis.ipynb`

The two files contain the same **56 original code-cell source texts**. The first file has no saved code execution counts or outputs. The second, executed copy has execution counts for **51 of 56** code cells and saved outputs in 39 cells. Some later model and interactive prediction cells are not recorded as executed. One saved Logistic Regression run contains a convergence warning.

The second copy includes historical validation outputs for the 31,962-row Kaggle-style racist/sexist tweet detection task (0 = other; 1 = racist/sexist; 7,991 rows in the validation partition):

| Original experiment | Validation accuracy | F1-score |
|---|---:|---:|
| Random Forest | 95.28% | 0.6180 |
| Logistic Regression | 94.17% | 0.5934 |
| Decision Tree | 93.12% | 0.5355 |
| XGBoost | 95.56% | 0.5749 |

These figures are copied from saved notebook outputs. They are not results from a fresh run in this repository and are not production benchmarks.

**Execution-account caution:** the saved executed copy's Colab `metadata.executionInfo.user.displayName` records **“Kaleesh Kaleesh”** for 54 of its 56 code cells. This is a Colab display-name field, not an authenticated attribution record or proof of who authored the work. It does not establish whether this person was a group member, nor does it prove that Ajith personally executed those cells. The Ajith-named uploaded copy has zero saved code execution counts or outputs. Confirm the role and attribution with the original team/coursework records before using the saved execution metadata as personal evidence. No Colab account ID is reproduced here.

## 3. Technical issues identified in the supplied notebook

1. The notebook mounts Google Drive and uses machine-specific paths. The repository notebook now documents local `data/` paths.
2. In the original Bag-of-Words experiment, the vectorizer is fitted separately on the test tweets. This produces a different vocabulary rather than applying the training vocabulary to test data. The subsequent transformed test matrix is not a valid aligned input for that fitted model.
3. Text preprocessing loops use hard-coded row counts (31,962 and 17,197) instead of deriving the number of rows from the loaded data.
4. Bag-of-Words data is converted to dense arrays before `StandardScaler`; this is memory-heavy for larger text datasets.
5. The Sentiment140 section creates validation and test partitions but does not report their performance in the saved outputs.
6. The Kaggle-style dataset is a racist/sexist tweet detection task (0 = other; 1 = racist/sexist), whereas Sentiment140 is negative/positive polarity (0/4 in the original file). They are separate tasks and should not be described as one three-class sentiment dataset.

## 4. Portfolio engineering additions made on 20 December 2026

The following files and workflow were added or revised as a separate, AI-assisted portfolio-maintenance effort. They should not be presented as original work from the earlier group submission:

- `src/sentiment_analysis.py`: a separate TF-IDF and scikit-learn Pipeline implementation with dataset loaders for the two documented CSV formats.
- `tests/test_sentiment_analysis.py`: automated checks for preprocessing, data loading, model construction, training, model selection and inference.
- `.github/workflows/quality-checks.yml`: an automated test and compile workflow.
- Updated notebook, README, dependencies and `.gitignore`.
- Added the upstream `LICENSE` text (GNU GPL version 3) to preserve the licence associated with the referenced notebook source.
- Updated GitHub profile README to link to the published project.

The portfolio pipeline compares Logistic Regression, Linear SVM and Multinomial Naive Bayes. It supports two different tasks: the Kaggle-style file is racist/sexist tweet detection (0 = other; 1 = racist/sexist), while Sentiment140 is negative/positive polarity (0/4 in the source file, normalised to 0/1 by the loader). Its prediction helper requires explicit class-name mappings so the two label meanings are not confused. Model choice is made on a validation partition; the chosen model is refitted on training plus validation data; the final test partition is kept separate for final evaluation. The pipeline saves validation comparisons, final test metrics and a complete fitted inference pipeline.

**AI-assisted development disclosure:** these additions were prepared with AI assistance through the connected GitHub account. The GitHub commits appear under the connected account identity. That commit identity records where the changes were committed; it is not independent evidence that every line was personally authored by the account owner. Review, understand, adapt and be ready to explain these additions before using them as evidence of individual coding ability. Follow any university rules on AI assistance and disclosure.

## 5. Current verification status

- GitHub Actions run `50678517664` completed successfully on the source-code revision containing dataset-specific prediction labels.
- Unit tests: **7 passed** on small synthetic sample data.
- Python source compilation: **passed**.
- A subsequent notebook-only cleanup triggered another workflow run; the code and test revision above is the latest completed run with the seven-test suite.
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


## 7. Evidence that would support Ajith's individual contribution

The current public repository proves that the repository is under the `Ajithf` account and contains the files documented above. The group notebook's author metadata and filename also name Ajith as a portfolio contributor. Neither fact proves that Ajith personally wrote every original cell. For a defensible individual account, keep the original coursework brief, team member list, version history, personal notes, presentation/demo materials and a clear mapping of personally completed tasks to notebook sections. The later portfolio engineering work is explicitly marked as AI-assisted and should be described as such.
