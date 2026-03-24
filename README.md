# 🎬 Sentiment Analysis of IMDB Movie Reviews

> Classifying movie reviews as positive or negative using a Naive Bayes classifier in R — with 85.32% accuracy and AUC of 0.9283.

---

## 📋 Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Project Pipeline](#project-pipeline)
- [Results](#results)
- [Top Predictive Words](#top-predictive-words)
- [Live Prediction Demo](#live-prediction-demo)
- [Project Structure](#project-structure)
- [Requirements](#requirements)
- [How to Run](#how-to-run)
- [Limitations](#limitations)
- [Future Work](#future-work)
- [Authors](#authors)
- [References](#references)

---

## Overview

This project implements a complete end-to-end **Natural Language Processing (NLP)** pipeline in R for binary sentiment classification of IMDB movie reviews. Given a review written in natural English, the system automatically determines whether the expressed sentiment is **positive** or **negative**.

The pipeline covers:
- Exploratory Data Analysis (EDA)
- Text preprocessing (HTML removal, stopword elimination, lemmatization)
- TF-IDF feature extraction
- Naive Bayes model training and evaluation
- Live prediction with confidence scores and word-level explanations

---

## Dataset

| Property | Value |
|---|---|
| Source | [IMDB Dataset – Kaggle](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews) |
| Total reviews (raw) | 50,000 |
| Duplicates removed | 418 |
| Final unique reviews | 49,582 |
| Positive reviews | 24,884 (50.18%) |
| Negative reviews | 24,698 (49.81%) |
| Class balance | Near-perfect — no correction needed |

The dataset was originally compiled by Maas et al. (2011) and uses star ratings as labels: **positive ≥ 7/10**, **negative ≤ 4/10**.

---

## Project Pipeline

```
Raw Reviews
    │
    ▼
1. Data Loading & EDA
    │  → Sentiment distribution, review length analysis,
    │    word frequency plots, word clouds
    ▼
2. Text Preprocessing
    │  → Remove HTML tags → Lowercase → Remove URLs
    │  → Replace punctuation → Remove stopwords → Lemmatize
    │  → Remove short words (≤ 2 chars)
    ▼
3. Train/Test Split  (80% / 20%)
    │  → Done BEFORE feature extraction to prevent data leakage
    ▼
4. TF-IDF Feature Extraction
    │  → Vocabulary pruned from ~87,000 → 18,694 words
    │  → Matrix: 39,665 × 18,694 (training), 9,917 × 18,694 (test)
    ▼
5. Naive Bayes Model Training
    │  → Package: quanteda.textmodels
    │  → Laplace smoothing (smooth = 1), uniform prior
    ▼
6. Evaluation
    │  → Accuracy, Precision, Recall, F1, AUC, Confusion Matrix, ROC Curve
    ▼
7. Live Prediction Demo
       → Any new review → confidence score + top influential words
```

---

## Results

| Metric | Score |
|---|---|
| **Accuracy** | **85.32%** |
| Precision | ~85% |
| Recall | 85.92% |
| F1 Score | 85.08% |
| Specificity | 84.74% |
| **AUC** | **0.9283** |

All five classification metrics cluster around 85%, confirming the model is well-calibrated with **no detectable class bias**. The AUC of 0.9283 places the model in the **"excellent"** discrimination range.

---

## Top Predictive Words

**Positive predictors** (highest log probability ratio):

`matthau` · `wonderfully` · `unforgettable` · `excellently` · `superb` · `beautifully` · `timeless`

**Negative predictors** (strongest complaint signals):

`waste` · `awful` · `terrible` · `unwatchable` · `pointless` · `pathetic` · `amateurish`

> **Key insight:** Negative language is more concentrated — words like "waste" and "awful" have stronger log ratios than their positive counterparts. Actor names (e.g., "matthau") also carry strong positive sentiment signal.

---

## Live Prediction Demo

The prediction function accepts any review text and returns:
- Predicted sentiment (POSITIVE / NEGATIVE)
- Confidence percentage
- Top 5 most influential words for that prediction

**Example results:**

| Review | Prediction | Confidence |
|---|---|---|
| *"brilliant, masterpiece, superb, captivating"* | POSITIVE | 79.87% |
| *"waste, terrible, awful, garbage"* | NEGATIVE | 95.76% |
| *"stunning but confusing and disappointing"* | NEGATIVE | 57.92% |
| *The Dark Knight review* | POSITIVE | 95.04% |
| *Sharknado review* | NEGATIVE | 99.36% |

> Mixed reviews correctly produce low confidence scores, demonstrating proper model calibration.

---

## Project Structure

```
├── IMDB_Sentiment_Analysis.R      # Main R script (full pipeline)
├── IMDB Dataset.csv               # Raw dataset (download from Kaggle)
├── IMDB_Sentiment_Analysis_Report.pdf  # Full project report
└── README.md
```

---

## Requirements

**R version:** 3.6+

Install the required packages in R:

```r
install.packages(c(
  "readr",
  "dplyr",
  "ggplot2",
  "stringr",
  "tidytext",
  "textstem",
  "text2vec",
  "Matrix",
  "quanteda",
  "quanteda.textmodels",
  "caret",
  "pROC",
  "wordcloud",
  "RColorBrewer",
  "reshape2"
))
```

---

## How to Run

1. **Clone the repository**
   ```bash
   git clone https://github.com/your-username/imdb-sentiment-analysis.git
   cd imdb-sentiment-analysis
   ```

2. **Download the dataset**

   Download `IMDB Dataset.csv` from [Kaggle](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews) and place it in the project root directory.

3. **Run the main script in R or RStudio**
   ```r
   source("IMDB_Sentiment_Analysis.R")
   ```

4. **Use the live prediction function**
   ```r
   predict_sentiment("This film was an absolute masterpiece. Beautifully crafted.")
   # → POSITIVE | Confidence: 93.4% | Top words: masterpiece, beautifully, crafted...
   ```

---

## Limitations

- **No word order awareness** — "not good" is treated as "not" + "good" separately (bag-of-words limitation)
- **No sarcasm detection** — ironic praise like *"Oh brilliant, another terrible sequel"* may be misclassified
- **Actor name bias** — names of acclaimed actors score positively regardless of review context
- **Binary only** — nuanced reviews are forced into just two categories

---

## Future Work

- [ ] Add bigrams and trigrams to capture phrases like "not good", "highly recommended"
- [ ] Apply transformer models (BERT, RoBERTa) for context-aware understanding
- [ ] Extend to multi-class sentiment (very positive / positive / neutral / negative / very negative)
- [ ] Build an interactive Shiny web application for real-time predictions
- [ ] Benchmark against Logistic Regression, SVM, and Random Forest

---

## References

Maas, A. L., Daly, R. E., Pham, P. T., Huang, D., Ng, A. Y., & Potts, C. (2011). *Learning word vectors for sentiment analysis.* Proceedings of the 49th Annual Meeting of the ACL, Portland, Oregon, pp. 142–150.

- Silge, J., & Robinson, D. (2017). *Text Mining with R: A Tidy Approach.* O'Reilly Media.
- James, G., Witten, D., Hastie, T., & Tibshirani, R. (2013). *An Introduction to Statistical Learning.* Springer.
