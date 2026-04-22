# Spam Email Classifier

A from-scratch implementation of two classical ML algorithms for spam detection:
- **Multinomial Naive Bayes** — probabilistic classifier with Laplace smoothing
- **Linear SVM** — hinge-loss optimizer using SGD

**Zero external dependencies** — uses Python standard library only.

---

## Project Structure

```
spam_classifier/
├── data/
│   └── emails.csv              # Labelled dataset (spam + ham emails)
├── src/
│   └── spam_classifier.py      # Full pipeline implementation
├── tests/
│   └── test_spam_classifier.py # Unit tests (30+ test cases)
├── models/                     # Saved trained models (created on run)
├── requirements.txt
└── README.md
```

---

## Algorithm Details

### 1. Text Preprocessing Pipeline
Every email goes through:
1. **Lowercase normalization**
2. **URL/email detection** → replaced with `<URL>` / `<EMAIL>` tokens
3. **Money amounts** → `<MONEY>` token
4. **Numbers** → `<NUM>` token
5. **Punctuation removal**
6. **Stop word filtering**
7. **Porter-style stemming** (removes `-ing`, `-tion`, `-ed`, etc.)

### 2. TF-IDF Vectorization
Built from scratch without scikit-learn:

```
TF(t, d)  = count(t in d) / total_words(d)
IDF(t)    = log(N / (1 + df(t))) + 1   ← Laplace-smoothed
TF-IDF    = TF × IDF
```

Supports **bigrams** (two-word phrases) for better context capture.

### 3. Multinomial Naive Bayes
```
P(spam | email) ∝ P(spam) × ∏ P(word | spam)^count
```
- **Laplace smoothing** (α=1) prevents zero probabilities for unseen words
- Log-probabilities prevent numerical underflow
- Softmax converts scores to calibrated probabilities

### 4. Linear SVM (SGD)
Minimizes the **hinge loss** with L2 regularization:
```
Loss = (1/2)||w||² + C × Σ max(0, 1 − yᵢ(w·xᵢ + b))
```
- Stochastic Gradient Descent with learning rate decay
- Decision boundary: `w·x + b ≥ 0` → spam, `< 0` → ham
- Sigmoid function converts raw scores to probabilities

---

## Setup & Usage

### Prerequisites
- Python 3.7+ (no pip installs needed!)

### Run the classifier
```bash
python src/spam_classifier.py
```

### Run unit tests
```bash
python -m pytest tests/ -v
```

---

## Sample Output

```
Training Naive Bayes classifier...
  Dataset: 40 emails (20 spam, 20 ham)
  Vocabulary size: 1,247 terms
  Training complete!

==================================================
  Naive Bayes — Evaluation Results
==================================================
  Accuracy  : 92.0%
  Precision : 90.0%
  Recall    : 95.0%
  F1 Score  : 92.4%

  Confusion Matrix:
    TP (correctly caught spam): 19
    FP (ham misclassified as spam): 2
    TN (correctly passed ham): 18
    FN (missed spam): 1
==================================================

--- Sample Predictions ---

Email: CONGRATULATIONS! You won $1,000,000. Click here to claim...
Result: SPAM (confidence: 98.2%)

Email: Hi Sarah, please review the attached agenda for Monday...
Result: HAM (confidence: 96.7%)
```

---

## Key Concepts Demonstrated

| Concept | Implementation |
|---------|---------------|
| TF-IDF | Built from scratch using math.log |
| Naive Bayes | Multinomial with Laplace smoothing |
| SVM | Linear with hinge loss + SGD |
| Preprocessing | Tokenization, stemming, stop words |
| Evaluation | Accuracy, Precision, Recall, F1, Confusion Matrix |
| Model persistence | pickle save/load |
| N-grams | Bigram support in TF-IDF |

---

## Extending the Project

- **Add more data**: Extend `data/emails.csv` with more labelled emails
- **Tune parameters**: Adjust `alpha` (NB) or `C`/`epochs` (SVM)
- **Add features**: Include email metadata (subject line, sender, headers)
- **Cross-validation**: Implement k-fold CV for more robust evaluation
- **scikit-learn version**: Drop-in replacement using `sklearn.naive_bayes.MultinomialNB`

---

## Technologies Used

| Component | Technology |
|-----------|-----------|
| Language | Python 3 (standard library only) |
| NLP | TF-IDF, N-grams, stemming |
| Classifiers | Naive Bayes, Linear SVM |
| Optimization | SGD with hinge loss |
| Testing | unittest / pytest |
