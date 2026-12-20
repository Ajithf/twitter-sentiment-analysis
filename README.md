# Twitter Sentiment Analysis

**Group project — portfolio contributor: Ajith Francis Santhiyagu**

A Python and Natural Language Processing (NLP) project exploring sentiment classification of Twitter posts. The supplied notebook covers text exploration, preprocessing, feature extraction, word embeddings, several machine-learning classifiers, and an example sentiment-prediction workflow.

## Project overview

This repository presents a group-project notebook as part of **Ajith Francis Santhiyagu's** technical portfolio. The repository identifies his portfolio contribution without claiming that he was the sole author of the group work.

### Work covered in the notebook

- Exploratory analysis of tweet labels and text length
- Word-frequency and word-cloud visualisations
- Hashtag extraction and frequency analysis
- Tokenisation, stop-word removal and stemming
- Bag-of-Words feature extraction using `CountVectorizer`
- Word2Vec exploration using Gensim
- Experiments with Random Forest, Logistic Regression, Decision Tree, Support Vector Machine, XGBoost and Multinomial Naive Bayes
- A basic user-input sentiment prediction example

## Repository structure

```text
twitter-sentiment-analysis/
├── notebooks/
│   └── Twitter_Sentiment_Analysis_Ajith_Francis_Santhiyagu.ipynb
├── src/
│   └── sentiment_analysis.py
├── tests/
│   └── test_sentiment_analysis.py
├── .github/workflows/quality-checks.yml
├── .gitignore
├── README.md
└── requirements.txt
```

## Getting started

### 1. Clone the repository

```bash
git clone https://github.com/Ajithf/twitter-sentiment-analysis.git
cd twitter-sentiment-analysis
```

### 2. Create a virtual environment

**Windows (PowerShell):**

```powershell
py -m venv .venv
.venv\\Scripts\\Activate.ps1
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Prepare the datasets

The notebook expects datasets that are not included in this repository. Obtain them from an authorised source and place these files in a local `data/` directory:

- `train_tweet.csv`
- `test_tweets.csv`
- `training.1600000.processed.noemoticon.csv`

Do not commit datasets unless you have permission to redistribute them. Trained model files are also excluded.

### 5. Run the notebook

Start Jupyter Lab:

```bash
jupyter lab
```

Open `notebooks/Twitter_Sentiment_Analysis_Ajith_Francis_Santhiyagu.ipynb` and run cells in order. The notebook contains multiple experimental sections and dataset assumptions; it has not been independently revalidated end-to-end as part of this upload.

## Reproducible training pipeline (recommended)

A clean baseline pipeline is provided in `src/sentiment_analysis.py`. It uses a single scikit-learn `Pipeline` per model so the TF-IDF vocabulary is fitted only on training data and reused consistently for validation and inference. It compares Logistic Regression, Linear SVM and Multinomial Naive Bayes with a stratified holdout split, exports weighted metrics and confusion matrices, and saves the best complete pipeline (preprocessing + vectorizer + classifier).

For the Kaggle-style dataset with `tweet` and `label` columns:

```bash
python -m src.sentiment_analysis --data data/train_tweet.csv --format tweet
```

For the original six-column Sentiment140 CSV (labels 0 and 4):

```bash
python -m src.sentiment_analysis --data data/training.1600000.processed.noemoticon.csv --format sentiment140
```

Generated models and reports are written to `models/` and are intentionally not committed. Run the automated checks with `pytest -q`. The GitHub Actions workflow runs these checks on pushes and pull requests.

## Technical notes and limitations

- The notebook contains separate experiments using different datasets and label conventions. Check each dataset's labels before interpreting predictions.
- In one earlier section, a separate vectorizer is fitted to the test data rather than reusing the training vectorizer. This can make train/test feature spaces incompatible.
- The notebook scales text-derived features in one experiment. Review whether the selected scaler is appropriate for sparse text features.
- The final Naive Bayes example assumes the model and vectorizer have been trained and saved before loading them.
- Re-run the workflow in a clean environment and record fresh validation metrics before making performance claims.

## Group-project attribution

**Portfolio contributor:** Ajith Francis Santhiyagu  
**GitHub:** [@Ajithf](https://github.com/Ajithf)

The uploaded notebook's embedded Colab provenance contains a link to an earlier public notebook:
[roshank1605A04/Twitter-Sentiment-Analysis](https://github.com/roshank1605A04/Twitter-Sentiment-Analysis/blob/master/Twitter_Sentiment.ipynb).

This source reference is disclosed for attribution transparency. The supplied materials did not identify the complete group-member list or establish ownership/licensing terms. Add all confirmed contributors and any required source acknowledgements before presenting the repository as the group's complete work or redistributing material.

---

*Educational group project for portfolio demonstration. It is not a production sentiment-analysis service.*
