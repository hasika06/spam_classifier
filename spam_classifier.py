"""
Spam Email Classifier
=====================
Detects and filters spam emails using two classical ML approaches:
  1. Multinomial Naive Bayes  (fast, probabilistic, great baseline)
  2. Support Vector Machine   (higher accuracy on text classification)

Features:
  - TF-IDF vectorization with N-gram support
  - Full preprocessing pipeline (stopwords, stemming, cleaning)
  - Model persistence (save/load trained models)
  - Detailed classification report and confusion matrix
  - Interactive email testing

Author: [Your Name]
Date: 2024
"""

import os
import re
import pickle
import csv
import math
import string
from collections import defaultdict, Counter


# ──────────────────────────────────────────────
#  Minimal stop words (no external library needed)
# ──────────────────────────────────────────────
STOP_WORDS = {
    "a", "an", "the", "is", "it", "in", "on", "at", "to", "for",
    "of", "and", "or", "but", "with", "this", "that", "these", "those",
    "be", "been", "was", "were", "are", "have", "has", "had", "do",
    "does", "did", "will", "would", "could", "should", "may", "might",
    "i", "me", "my", "we", "our", "you", "your", "he", "she", "they",
    "his", "her", "its", "their", "if", "as", "by", "from", "so",
    "up", "out", "not", "no", "can", "just", "about", "more", "also",
}


# ──────────────────────────────────────────────
#  Simple Porter-like stemmer
# ──────────────────────────────────────────────
def simple_stem(word: str) -> str:
    """Light stemmer: removes common English suffixes."""
    suffixes = ["ing", "tion", "ness", "ment", "ful", "less",
                "able", "ible", "ed", "er", "est", "ly", "ies", "es", "s"]
    for suffix in suffixes:
        if word.endswith(suffix) and len(word) - len(suffix) > 2:
            return word[:-len(suffix)]
    return word


# ══════════════════════════════════════════════
#  TEXT PREPROCESSOR
# ══════════════════════════════════════════════
class TextPreprocessor:
    """
    Cleans and normalizes raw email text for feature extraction.

    Pipeline:
        1. Lowercase
        2. Remove URLs and email addresses
        3. Replace numbers with <NUM> token
        4. Remove punctuation
        5. Tokenize
        6. Remove stop words
        7. Apply stemming
    """

    def preprocess(self, text: str) -> list:
        """Return list of cleaned tokens from raw text."""
        text = text.lower()
        text = re.sub(r'http\S+|www\.\S+', ' <URL> ', text)
        text = re.sub(r'\S+@\S+', ' <EMAIL> ', text)
        text = re.sub(r'\$[\d,]+', ' <MONEY> ', text)
        text = re.sub(r'\d+%', ' <PERCENT> ', text)
        text = re.sub(r'\d+', ' <NUM> ', text)
        text = text.translate(str.maketrans('', '', string.punctuation))
        tokens = text.split()
        tokens = [t for t in tokens if t not in STOP_WORDS and len(t) > 1]
        tokens = [simple_stem(t) for t in tokens]
        return tokens

    def preprocess_to_string(self, text: str) -> str:
        return ' '.join(self.preprocess(text))


# ══════════════════════════════════════════════
#  TF-IDF VECTORIZER (built from scratch)
# ══════════════════════════════════════════════
class TFIDFVectorizer:
    """
    Term Frequency – Inverse Document Frequency vectorizer.

    TF(t,d)  = count of term t in document d / total terms in d
    IDF(t)   = log(N / (1 + df(t)))   [with smoothing]
    TF-IDF   = TF * IDF
    """

    def __init__(self, max_features: int = 3000, ngram_range: tuple = (1, 2)):
        self.max_features = max_features
        self.ngram_range = ngram_range
        self.vocabulary = {}        # term → index
        self.idf_values = {}        # term → idf score
        self.is_fitted = False

    def _get_ngrams(self, tokens: list) -> list:
        """Generate unigrams and bigrams from token list."""
        ngrams = []
        for n in range(self.ngram_range[0], self.ngram_range[1] + 1):
            for i in range(len(tokens) - n + 1):
                ngram = '_'.join(tokens[i:i + n])
                ngrams.append(ngram)
        return ngrams

    def fit(self, corpus: list):
        """
        Learn vocabulary and IDF values from a list of token lists.

        Args:
            corpus: List of token lists (one per document).
        """
        N = len(corpus)
        df = defaultdict(int)  # document frequency

        all_term_counts = Counter()
        for tokens in corpus:
            ngrams = self._get_ngrams(tokens)
            unique_terms = set(ngrams)
            for term in unique_terms:
                df[term] += 1
            all_term_counts.update(ngrams)

        # Select top max_features by total count
        top_terms = [term for term, _ in all_term_counts.most_common(self.max_features)]
        self.vocabulary = {term: idx for idx, term in enumerate(top_terms)}

        # Compute IDF with Laplace smoothing
        for term in self.vocabulary:
            self.idf_values[term] = math.log(N / (1 + df[term])) + 1

        self.is_fitted = True
        return self

    def transform(self, corpus: list) -> list:
        """
        Convert corpus to TF-IDF vectors (list of dicts).

        Args:
            corpus: List of token lists.
        Returns:
            List of sparse vectors (dict: index → tfidf score).
        """
        if not self.is_fitted:
            raise RuntimeError("Vectorizer must be fitted before transform.")

        vectors = []
        for tokens in corpus:
            ngrams = self._get_ngrams(tokens)
            total_terms = len(ngrams) if ngrams else 1
            tf = Counter(ngrams)

            vec = {}
            for term, count in tf.items():
                if term in self.vocabulary:
                    idx = self.vocabulary[term]
                    tfidf = (count / total_terms) * self.idf_values[term]
                    vec[idx] = tfidf
            vectors.append(vec)
        return vectors

    def fit_transform(self, corpus: list) -> list:
        self.fit(corpus)
        return self.transform(corpus)

    def get_feature_names(self) -> list:
        inv = {v: k for k, v in self.vocabulary.items()}
        return [inv[i] for i in range(len(self.vocabulary))]


# ══════════════════════════════════════════════
#  NAIVE BAYES CLASSIFIER (Multinomial)
# ══════════════════════════════════════════════
class NaiveBayesClassifier:
    """
    Multinomial Naive Bayes for text classification.

    P(class | doc) ∝ P(class) * ∏ P(word | class)^count

    Uses log-probabilities to avoid underflow.
    Laplace smoothing prevents zero probabilities for unseen words.
    """

    def __init__(self, alpha: float = 1.0):
        """
        Args:
            alpha: Laplace smoothing parameter (1.0 = add-1 smoothing).
        """
        self.alpha = alpha
        self.class_log_prior = {}
        self.feature_log_prob = {}
        self.classes = []
        self.vocab_size = 0

    def fit(self, X: list, y: list):
        """
        Train the Naive Bayes model.

        Args:
            X: List of sparse TF-IDF vectors (dict: feature_idx → value).
            y: List of labels (0 = ham, 1 = spam).
        """
        self.classes = list(set(y))
        N = len(y)

        class_counts = Counter(y)
        for cls in self.classes:
            self.class_log_prior[cls] = math.log(class_counts[cls] / N)

        # Aggregate feature counts per class
        feature_counts = {cls: defaultdict(float) for cls in self.classes}
        class_totals = {cls: 0.0 for cls in self.classes}

        for vec, label in zip(X, y):
            for feat_idx, value in vec.items():
                feature_counts[label][feat_idx] += value
                class_totals[label] += value

        # Find vocab size (max feature index + 1)
        all_indices = set()
        for vec in X:
            all_indices.update(vec.keys())
        self.vocab_size = max(all_indices) + 1 if all_indices else 1

        # Compute log probabilities with Laplace smoothing
        self.feature_log_prob = {}
        for cls in self.classes:
            total_with_smoothing = class_totals[cls] + self.alpha * self.vocab_size
            self.feature_log_prob[cls] = {}
            for feat_idx in all_indices:
                count = feature_counts[cls].get(feat_idx, 0) + self.alpha
                self.feature_log_prob[cls][feat_idx] = math.log(count / total_with_smoothing)

            # Default log prob for unseen features
            self.feature_log_prob[cls]['default'] = math.log(
                self.alpha / total_with_smoothing
            )

        return self

    def predict_proba(self, X: list) -> list:
        """
        Compute class probabilities for each document.

        Returns:
            List of dicts {class: probability}.
        """
        results = []
        for vec in X:
            log_probs = {}
            for cls in self.classes:
                log_p = self.class_log_prior[cls]
                for feat_idx, value in vec.items():
                    log_p += self.feature_log_prob[cls].get(
                        feat_idx,
                        self.feature_log_prob[cls]['default']
                    ) * value
                log_probs[cls] = log_p

            # Convert log probs to probabilities via softmax
            max_log = max(log_probs.values())
            exp_probs = {cls: math.exp(lp - max_log) for cls, lp in log_probs.items()}
            total = sum(exp_probs.values())
            probs = {cls: p / total for cls, p in exp_probs.items()}
            results.append(probs)
        return results

    def predict(self, X: list) -> list:
        """Predict class label for each document."""
        proba = self.predict_proba(X)
        return [max(p, key=p.get) for p in proba]


# ══════════════════════════════════════════════
#  SVM CLASSIFIER (Linear, SGD-based)
# ══════════════════════════════════════════════
class LinearSVMClassifier:
    """
    Linear Support Vector Machine using Stochastic Gradient Descent.

    Minimizes:  (1/2)||w||² + C * Σ max(0, 1 - y_i(w·x_i + b))
    (Hinge loss with L2 regularization)

    This is a simplified linear SVM without kernel trick.
    Binary classification: labels must be -1 and +1.
    """

    def __init__(self, C: float = 1.0, lr: float = 0.01,
                 epochs: int = 100, tol: float = 1e-4):
        """
        Args:
            C:      Regularization parameter (larger = less regularization).
            lr:     Learning rate for SGD.
            epochs: Number of training iterations.
            tol:    Convergence tolerance.
        """
        self.C = C
        self.lr = lr
        self.epochs = epochs
        self.tol = tol
        self.weights = {}   # sparse weight vector
        self.bias = 0.0
        self.classes = []
        self.label_map = {}   # original label → -1/+1
        self.inv_label_map = {}

    def _to_svm_label(self, label):
        return self.label_map[label]

    def fit(self, X: list, y: list):
        """
        Train SVM using SGD with hinge loss.

        Args:
            X: List of sparse vectors (dict: feat_idx → value).
            y: List of labels.
        """
        self.classes = list(set(y))
        if len(self.classes) != 2:
            raise ValueError("LinearSVM only supports binary classification.")

        self.label_map = {self.classes[0]: -1, self.classes[1]: 1}
        self.inv_label_map = {-1: self.classes[0], 1: self.classes[1]}

        y_svm = [self._to_svm_label(label) for label in y]
        n = len(X)

        for epoch in range(self.epochs):
            # Shuffle data each epoch
            indices = list(range(n))
            for i in range(n - 1, 0, -1):
                j = int((i + 1) * ((epoch * 1337 + i * 42) % 100) / 100)
                indices[i], indices[j] = indices[j], indices[i]

            lr_t = self.lr / (1 + epoch * 0.01)  # learning rate decay

            for idx in indices:
                x_i = X[idx]
                y_i = y_svm[idx]

                # Compute decision score: w·x + b
                score = self.bias
                for feat_idx, val in x_i.items():
                    score += self.weights.get(feat_idx, 0.0) * val

                # SGD update
                if y_i * score < 1:
                    # Misclassified or within margin: hinge loss gradient
                    for feat_idx, val in x_i.items():
                        w = self.weights.get(feat_idx, 0.0)
                        self.weights[feat_idx] = (
                            w * (1 - lr_t / n) + lr_t * self.C * y_i * val
                        )
                    self.bias += lr_t * self.C * y_i
                else:
                    # Correct and outside margin: only regularization
                    for feat_idx in list(self.weights):
                        self.weights[feat_idx] *= (1 - lr_t / n)

        return self

    def decision_function(self, X: list) -> list:
        """Compute raw decision scores."""
        scores = []
        for vec in X:
            score = self.bias
            for feat_idx, val in vec.items():
                score += self.weights.get(feat_idx, 0.0) * val
            scores.append(score)
        return scores

    def predict(self, X: list) -> list:
        """Predict class labels."""
        scores = self.decision_function(X)
        return [self.inv_label_map[1 if s >= 0 else -1] for s in scores]

    def predict_proba(self, X: list) -> list:
        """Approximate probabilities using sigmoid on decision scores."""
        scores = self.decision_function(X)
        results = []
        for score in scores:
            prob_pos = 1 / (1 + math.exp(-score))
            results.append({
                self.classes[1]: prob_pos,
                self.classes[0]: 1 - prob_pos
            })
        return results


# ══════════════════════════════════════════════
#  SPAM CLASSIFIER (main orchestrator)
# ══════════════════════════════════════════════
class SpamClassifier:
    """
    End-to-end spam detection pipeline:
        Raw email text → Preprocessing → TF-IDF → ML Model → Prediction

    Supports Naive Bayes and SVM classifiers with model persistence.
    """

    def __init__(self, classifier_type: str = "naive_bayes",
                 max_features: int = 3000):
        """
        Args:
            classifier_type: 'naive_bayes' or 'svm'
            max_features:    Maximum TF-IDF vocabulary size
        """
        self.classifier_type = classifier_type
        self.preprocessor = TextPreprocessor()
        self.vectorizer = TFIDFVectorizer(max_features=max_features, ngram_range=(1, 2))

        if classifier_type == "naive_bayes":
            self.model = NaiveBayesClassifier(alpha=1.0)
        elif classifier_type == "svm":
            self.model = LinearSVMClassifier(C=1.0, lr=0.01, epochs=100)
        else:
            raise ValueError(f"Unknown classifier: {classifier_type}. Use 'naive_bayes' or 'svm'.")

        self.is_trained = False
        self.train_history = {}

    def _preprocess_corpus(self, texts: list) -> list:
        return [self.preprocessor.preprocess(text) for text in texts]

    def train(self, texts: list, labels: list):
        """
        Train the full pipeline (preprocess → vectorize → fit model).

        Args:
            texts:  List of raw email strings.
            labels: List of labels ('spam' or 'ham').
        """
        print(f"Training {self.classifier_type.replace('_', ' ').title()} classifier...")
        print(f"  Dataset: {len(texts)} emails ({labels.count('spam')} spam, {labels.count('ham')} ham)")

        tokens = self._preprocess_corpus(texts)
        X = self.vectorizer.fit_transform(tokens)
        self.model.fit(X, labels)

        self.is_trained = True
        self.train_history = {
            "n_samples": len(texts),
            "spam_count": labels.count("spam"),
            "ham_count": labels.count("ham"),
            "vocab_size": len(self.vectorizer.vocabulary),
        }
        print(f"  Vocabulary size: {len(self.vectorizer.vocabulary):,} terms")
        print("  Training complete!\n")

    def predict(self, email_text: str) -> dict:
        """
        Classify a single email.

        Args:
            email_text: Raw email string.
        Returns:
            dict with keys: label, confidence, spam_prob, ham_prob, top_features
        """
        if not self.is_trained:
            raise RuntimeError("Model must be trained before predicting.")

        tokens = self.preprocessor.preprocess(email_text)
        vec = self.vectorizer.transform([tokens])
        label = self.model.predict(vec)[0]
        proba = self.model.predict_proba(vec)[0]

        # Find top contributing features
        top_features = self._get_top_features(vec[0], label)

        return {
            "label": label,
            "is_spam": label == "spam",
            "confidence": round(proba[label] * 100, 1),
            "spam_prob": round(proba.get("spam", 0) * 100, 1),
            "ham_prob": round(proba.get("ham", 0) * 100, 1),
            "top_features": top_features,
        }

    def _get_top_features(self, vec: dict, label: str, top_n: int = 10) -> list:
        """Return the most influential tokens for the prediction."""
        inv_vocab = {v: k for k, v in self.vectorizer.vocabulary.items()}
        feature_scores = []
        for feat_idx, tfidf_val in vec.items():
            if feat_idx in inv_vocab:
                feature_scores.append((inv_vocab[feat_idx], tfidf_val))
        feature_scores.sort(key=lambda x: -x[1])
        return [f[0] for f in feature_scores[:top_n]]

    def evaluate(self, texts: list, labels: list) -> dict:
        """
        Evaluate the model on a test set and return full classification report.

        Args:
            texts:  List of raw email strings.
            labels: True labels ('spam' or 'ham').
        Returns:
            Dict with accuracy, precision, recall, F1, confusion matrix.
        """
        if not self.is_trained:
            raise RuntimeError("Model must be trained first.")

        tokens = self._preprocess_corpus(texts)
        X = self.vectorizer.transform(tokens)
        predictions = self.model.predict(X)

        tp = fp = tn = fn = 0
        for true, pred in zip(labels, predictions):
            if true == "spam" and pred == "spam":
                tp += 1
            elif true == "ham" and pred == "spam":
                fp += 1
            elif true == "ham" and pred == "ham":
                tn += 1
            elif true == "spam" and pred == "ham":
                fn += 1

        accuracy = (tp + tn) / len(labels) if labels else 0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = (2 * precision * recall / (precision + recall)
              if (precision + recall) > 0 else 0)

        return {
            "accuracy": round(accuracy * 100, 2),
            "precision": round(precision * 100, 2),
            "recall": round(recall * 100, 2),
            "f1_score": round(f1 * 100, 2),
            "confusion_matrix": {
                "TP (correctly caught spam)": tp,
                "FP (ham misclassified as spam)": fp,
                "TN (correctly passed ham)": tn,
                "FN (missed spam)": fn,
            },
            "total_evaluated": len(labels),
        }

    def save_model(self, path: str):
        """Pickle and save the trained model to disk."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({
                "classifier_type": self.classifier_type,
                "vectorizer": self.vectorizer,
                "model": self.model,
                "train_history": self.train_history,
            }, f)
        print(f"Model saved to: {path}")

    @classmethod
    def load_model(cls, path: str) -> "SpamClassifier":
        """Load a previously saved model from disk."""
        with open(path, "rb") as f:
            data = pickle.load(f)
        instance = cls(classifier_type=data["classifier_type"])
        instance.vectorizer = data["vectorizer"]
        instance.model = data["model"]
        instance.train_history = data["train_history"]
        instance.is_trained = True
        print(f"Model loaded from: {path}")
        return instance


# ──────────────────────────────────────────────
#  DATA LOADING
# ──────────────────────────────────────────────
def load_dataset(csv_path: str) -> tuple:
    """
    Load emails dataset from CSV file.

    Expected format: label,text
    Labels: 'spam' or 'ham'

    Returns:
        Tuple of (texts, labels)
    """
    texts, labels = [], []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            labels.append(row["label"].strip())
            texts.append(row["text"].strip())
    return texts, labels


def train_test_split(texts: list, labels: list,
                     test_size: float = 0.2, seed: int = 42) -> tuple:
    """
    Split dataset into training and testing sets.

    Args:
        test_size: Fraction of data for testing (default 20%).
        seed:      Random seed for reproducibility.
    Returns:
        X_train, X_test, y_train, y_test
    """
    n = len(texts)
    indices = list(range(n))

    # Simple deterministic shuffle using seed
    for i in range(n - 1, 0, -1):
        j = (seed * (i + 1) * 1013) % (i + 1)
        indices[i], indices[j] = indices[j], indices[i]

    split_idx = int(n * (1 - test_size))
    train_idx = indices[:split_idx]
    test_idx = indices[split_idx:]

    X_train = [texts[i] for i in train_idx]
    X_test = [texts[i] for i in test_idx]
    y_train = [labels[i] for i in train_idx]
    y_test = [labels[i] for i in test_idx]

    return X_train, X_test, y_train, y_test


# ──────────────────────────────────────────────
#  MAIN DEMO
# ──────────────────────────────────────────────
def print_evaluation(name: str, metrics: dict):
    """Pretty print evaluation metrics."""
    print(f"\n{'='*50}")
    print(f"  {name} — Evaluation Results")
    print(f"{'='*50}")
    print(f"  Accuracy  : {metrics['accuracy']}%")
    print(f"  Precision : {metrics['precision']}%")
    print(f"  Recall    : {metrics['recall']}%")
    print(f"  F1 Score  : {metrics['f1_score']}%")
    print(f"\n  Confusion Matrix:")
    for key, val in metrics['confusion_matrix'].items():
        print(f"    {key}: {val}")
    print(f"{'='*50}\n")


def interactive_test(classifier: SpamClassifier):
    """Let user test the classifier on custom emails."""
    print("\n" + "="*50)
    print("  INTERACTIVE EMAIL TESTER")
    print("="*50)
    print("Paste an email and press Enter to classify it.")
    print("Type 'quit' to exit.\n")

    while True:
        print("Email text (or 'quit'):")
        user_input = input("> ").strip()
        if user_input.lower() in ["quit", "exit", "q", ""]:
            break

        result = classifier.predict(user_input)
        status = "SPAM" if result["is_spam"] else "LEGITIMATE"
        icon = "[!]" if result["is_spam"] else "[✓]"

        print(f"\n{icon} Classification: {status}")
        print(f"   Confidence  : {result['confidence']}%")
        print(f"   Spam prob   : {result['spam_prob']}%")
        print(f"   Ham prob    : {result['ham_prob']}%")
        print(f"   Key signals : {', '.join(result['top_features'][:5])}\n")


def main():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join(base_dir, "data", "emails.csv")
    model_dir = os.path.join(base_dir, "models")

    print("=" * 60)
    print("  SPAM EMAIL CLASSIFIER")
    print("  Naive Bayes + SVM | TF-IDF Features")
    print("=" * 60 + "\n")

    # ── Load data ──────────────────────────────
    print(f"Loading dataset from: {data_path}")
    texts, labels = load_dataset(data_path)
    print(f"Loaded {len(texts)} emails total.\n")

    X_train, X_test, y_train, y_test = train_test_split(texts, labels, test_size=0.2)
    print(f"Train set: {len(X_train)} emails | Test set: {len(X_test)} emails\n")

    # ── Train and evaluate Naive Bayes ────────
    nb_clf = SpamClassifier(classifier_type="naive_bayes")
    nb_clf.train(X_train, y_train)
    nb_metrics = nb_clf.evaluate(X_test, y_test)
    print_evaluation("Naive Bayes", nb_metrics)
    nb_clf.save_model(os.path.join(model_dir, "naive_bayes_model.pkl"))

    # ── Train and evaluate SVM ────────────────
    svm_clf = SpamClassifier(classifier_type="svm")
    svm_clf.train(X_train, y_train)
    svm_metrics = svm_clf.evaluate(X_test, y_test)
    print_evaluation("Linear SVM", svm_metrics)
    svm_clf.save_model(os.path.join(model_dir, "svm_model.pkl"))

    # ── Test on sample emails ─────────────────
    print("\n--- Sample Predictions (Naive Bayes) ---\n")
    test_emails = [
        "CONGRATULATIONS! You won $1,000,000. Click here to claim your FREE prize NOW!",
        "Hi Sarah, please review the attached agenda for our Monday morning team meeting.",
        "URGENT: Your bank account has been suspended. Verify your details immediately.",
        "Hey, are you free for lunch tomorrow? Let me know what time works for you.",
    ]

    for email in test_emails:
        result = nb_clf.predict(email)
        status = "SPAM" if result["is_spam"] else "HAM"
        print(f"Email : {email[:65]}...")
        print(f"Result: {status} (confidence: {result['confidence']}%)\n")

    # ── Interactive mode ───────────────────────
    run_interactive = input("Run interactive email tester? (y/n): ").strip().lower()
    if run_interactive == "y":
        interactive_test(nb_clf)

    print("\nDone! Models saved to the 'models/' directory.")


if __name__ == "__main__":
    main()
