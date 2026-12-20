# Twitter Sentiment Analysis

A Python and Natural Language Processing (NLP) project exploring sentiment classification of Twitter posts. The notebook covers text exploration, preprocessing, feature extraction, word embeddings, and machine-learning models.

## Project overview

This repository contains a Jupyter Notebook that demonstrates a workflow for analysing tweet text and predicting sentiment.

### Included workflow

- Exploratory data analysis and sentiment-label distribution
- Tweet length analysis and word-frequency visualisation
- Word clouds and hashtag frequency exploration
- Text tokenisation, stop-word removal, and stemming
- Bag-of-Words feature extraction with `CountVectorizer`
- Word2Vec exploration with Gensim
- Model experiments including Random Forest, Logistic Regression, Decision Tree, Support Vector Machine, XGBoost, and Multinomial Naive Bayes
- A basic interactive prediction example using a trained Naive Bayes model

## Repository structure

```text
twitter-sentiment-analysis/
├── notebooks/
│   └── Twitter_Sentiment_Analysis.ipynb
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

### 2. Create and activate a virtual environment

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

The notebook expects tweet datasets that are not included in this repository. Obtain the datasets from an authorised source and update the file paths in the notebook to point to your local copies.

The original notebook references these dataset files:

- `train_tweet.csv`
- `test_tweets.csv`
- `training.1600000.processed.noemoticon.csv`

Do not commit private, licensed, or personally identifiable datasets unless you have permission to redistribute them.

### 5. Run the notebook

Start Jupyter:

```bash
jupyter lab
```

Open `notebooks/Twitter_Sentiment_Analysis.ipynb` and run the cells in order. Some sections were designed for Google Colab and Google Drive; update those paths or mount your Drive before running those sections.

## Important implementation notes

This repository preserves the supplied notebook's analysis and experiments while removing saved cell outputs, execution counts, and environment-specific notebook metadata to keep the committed notebook clean.

The notebook contains multiple experimental sections and dataset assumptions. Before treating its reported metrics as final model performance, review and validate the following:

- Ensure training and test feature matrices use the **same fitted vectorizer**. Fitting a separate vectorizer on test data can produce incompatible features.
- The notebook applies scaling to sparse text-derived features in one section; verify that the chosen scaler and model are appropriate for sparse text data.
- Confirm the sentiment-label mapping for each dataset. The datasets used in the notebook may use different label conventions.
- Check that train/validation/test splitting and preprocessing are performed without data leakage.
- Re-run experiments in a clean environment and record reproducible metrics before making performance claims.

The repository does not include trained model artefacts or datasets. The final prediction section requires a model and vectorizer to be trained and saved first.

## Main technologies

- Python
- Jupyter Notebook
- Pandas and NumPy
- Matplotlib and Seaborn
- NLTK
- scikit-learn
- Gensim
- WordCloud
- XGBoost
- Joblib

## Future improvements

- Consolidate preprocessing into reusable, tested functions
- Use a single fitted text vectorizer for training, validation, and inference
- Add stratified evaluation and per-class precision, recall, and F1-score
- Compare TF-IDF, n-grams, and embedding-based representations
- Add reproducible configuration and random seeds
- Package inference into a small command-line or web application
- Add automated tests and a documented dataset acquisition process

## Author

**Ajith Francis Santhiyagu**

GitHub: [@Ajithf](https://github.com/Ajithf)

---

*This project is intended for educational and portfolio demonstration purposes. Validate datasets, preprocessing, and evaluation methodology before using predictions in a production setting.*
