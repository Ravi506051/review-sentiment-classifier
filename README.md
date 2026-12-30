# Review Sentiment Classifier

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![NLP](https://img.shields.io/badge/NLP-TF--IDF-5C6BC0)
![Scikit-learn](https://img.shields.io/badge/scikit--learn-Text%20Classification-F7931E)

A reproducible NLP baseline that classifies short review text as positive or negative using word/phrase TF-IDF and logistic regression.

## Workflow

```text
Generate balanced synthetic review examples
        |
        v
Stratified train / holdout split
        |
        v
TF-IDF word + bigram features
        |
        v
Logistic regression
        |
        v
Per-class precision, recall and F1
```

## Run

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

The dataset is generated from templates and fixed vocabulary. Holdout metrics are only a pipeline smoke test; they do not estimate performance on natural customer reviews.
