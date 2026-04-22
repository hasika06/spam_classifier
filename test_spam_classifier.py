"""
Unit Tests for Spam Email Classifier
=====================================
Tests cover: preprocessing, TF-IDF, Naive Bayes, SVM, and the full pipeline.
"""

import unittest
import sys
import os
import math

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from spam_classifier import (
    TextPreprocessor, TFIDFVectorizer,
    NaiveBayesClassifier, LinearSVMClassifier,
    SpamClassifier, simple_stem
)


# ── Tiny dataset for tests ────────────────────────────────
SPAM_TEXTS = [
    "FREE PRIZE! Claim your $1,000,000 cash reward NOW! Click here!",
    "WINNER! You have been selected for a FREE gift. Act immediately!",
    "Buy cheap Viagra online! No prescription required. Lowest prices!",
    "URGENT: Your account is suspended! Verify now or lose access forever.",
    "Make money fast! Guaranteed $500 daily. No experience needed!",
]

HAM_TEXTS = [
    "Hi, please find the meeting agenda attached for Monday morning.",
    "Dear team, the project report is due by end of this week.",
    "Hello, your order has been shipped and will arrive by Thursday.",
    "Good morning, can we schedule a call to discuss the Q4 budget?",
    "Hey, just wanted to follow up on the email I sent last week.",
]

ALL_TEXTS = SPAM_TEXTS + HAM_TEXTS
ALL_LABELS = ["spam"] * 5 + ["ham"] * 5


class TestStemmer(unittest.TestCase):

    def test_removes_ing(self):
        self.assertEqual(simple_stem("running"), "runn")

    def test_removes_tion(self):
        self.assertEqual(simple_stem("classification"), "classif")

    def test_removes_ed(self):
        self.assertEqual(simple_stem("classified"), "classifi")

    def test_short_word_unchanged(self):
        self.assertEqual(simple_stem("be"), "be")

    def test_no_suffix_unchanged(self):
        self.assertEqual(simple_stem("python"), "python")


class TestPreprocessor(unittest.TestCase):

    def setUp(self):
        self.pp = TextPreprocessor()

    def test_lowercases(self):
        tokens = self.pp.preprocess("HELLO WORLD")
        for t in tokens:
            self.assertEqual(t, t.lower())

    def test_removes_urls(self):
        tokens = self.pp.preprocess("Visit https://example.com for info")
        combined = " ".join(tokens)
        self.assertNotIn("example.com", combined)

    def test_replaces_money(self):
        tokens = self.pp.preprocess("Win $500 today")
        self.assertIn("<money>", tokens)

    def test_removes_stop_words(self):
        tokens = self.pp.preprocess("this is a test")
        self.assertNotIn("this", tokens)
        self.assertNotIn("is", tokens)
        self.assertNotIn("a", tokens)

    def test_returns_list(self):
        result = self.pp.preprocess("hello world")
        self.assertIsInstance(result, list)

    def test_empty_string(self):
        result = self.pp.preprocess("")
        self.assertIsInstance(result, list)


class TestTFIDFVectorizer(unittest.TestCase):

    def setUp(self):
        self.pp = TextPreprocessor()
        self.vect = TFIDFVectorizer(max_features=100, ngram_range=(1, 1))
        corpus = [self.pp.preprocess(t) for t in ALL_TEXTS]
        self.X = self.vect.fit_transform(corpus)

    def test_vocabulary_built(self):
        self.assertGreater(len(self.vect.vocabulary), 0)

    def test_output_length_matches_input(self):
        self.assertEqual(len(self.X), len(ALL_TEXTS))

    def test_each_vector_is_dict(self):
        for vec in self.X:
            self.assertIsInstance(vec, dict)

    def test_idf_values_positive(self):
        for term, idf in self.vect.idf_values.items():
            self.assertGreater(idf, 0)

    def test_transform_without_fit_raises(self):
        fresh_vect = TFIDFVectorizer()
        with self.assertRaises(RuntimeError):
            fresh_vect.transform([["hello", "world"]])

    def test_feature_names_match_vocab_size(self):
        names = self.vect.get_feature_names()
        self.assertEqual(len(names), len(self.vect.vocabulary))


class TestNaiveBayes(unittest.TestCase):

    def setUp(self):
        pp = TextPreprocessor()
        vect = TFIDFVectorizer(max_features=200, ngram_range=(1, 1))
        tokens = [pp.preprocess(t) for t in ALL_TEXTS]
        self.X = vect.fit_transform(tokens)
        self.nb = NaiveBayesClassifier(alpha=1.0)
        self.nb.fit(self.X, ALL_LABELS)

    def test_classes_detected(self):
        self.assertIn("spam", self.nb.classes)
        self.assertIn("ham", self.nb.classes)

    def test_predict_returns_list(self):
        preds = self.nb.predict(self.X)
        self.assertEqual(len(preds), len(ALL_TEXTS))

    def test_predict_valid_labels(self):
        preds = self.nb.predict(self.X)
        for pred in preds:
            self.assertIn(pred, ["spam", "ham"])

    def test_predict_proba_sums_to_one(self):
        proba = self.nb.predict_proba(self.X)
        for p in proba:
            total = sum(p.values())
            self.assertAlmostEqual(total, 1.0, places=5)

    def test_obvious_spam_detected(self):
        pp = TextPreprocessor()
        vect = TFIDFVectorizer(max_features=200)
        tokens = [pp.preprocess(t) for t in ALL_TEXTS]
        vect.fit(tokens)
        spam_tokens = pp.preprocess("FREE PRIZE WINNER CLICK NOW URGENT")
        spam_vec = vect.transform([spam_tokens])
        pred = self.nb.predict(spam_vec)[0]
        self.assertEqual(pred, "spam")


class TestLinearSVM(unittest.TestCase):

    def setUp(self):
        pp = TextPreprocessor()
        vect = TFIDFVectorizer(max_features=200, ngram_range=(1, 1))
        tokens = [pp.preprocess(t) for t in ALL_TEXTS]
        self.X = vect.fit_transform(tokens)
        self.svm = LinearSVMClassifier(C=1.0, lr=0.05, epochs=50)
        self.svm.fit(self.X, ALL_LABELS)

    def test_predict_returns_list(self):
        preds = self.svm.predict(self.X)
        self.assertEqual(len(preds), len(ALL_TEXTS))

    def test_predict_valid_labels(self):
        preds = self.svm.predict(self.X)
        for pred in preds:
            self.assertIn(pred, ["spam", "ham"])

    def test_decision_function_returns_floats(self):
        scores = self.svm.decision_function(self.X)
        for s in scores:
            self.assertIsInstance(s, float)

    def test_predict_proba_sums_to_one(self):
        proba = self.svm.predict_proba(self.X)
        for p in proba:
            self.assertAlmostEqual(sum(p.values()), 1.0, places=5)

    def test_invalid_classifier_raises(self):
        with self.assertRaises(ValueError):
            bad = LinearSVMClassifier()
            bad.fit(self.X, ["spam", "ham", "neutral"] + ALL_LABELS[3:])


class TestSpamClassifierPipeline(unittest.TestCase):

    def setUp(self):
        self.clf = SpamClassifier(classifier_type="naive_bayes", max_features=200)
        self.clf.train(ALL_TEXTS, ALL_LABELS)

    def test_predict_result_structure(self):
        result = self.clf.predict("FREE prize click now")
        self.assertIn("label", result)
        self.assertIn("is_spam", result)
        self.assertIn("confidence", result)
        self.assertIn("spam_prob", result)
        self.assertIn("ham_prob", result)
        self.assertIn("top_features", result)

    def test_probabilities_sum_to_100(self):
        result = self.clf.predict("hello world")
        self.assertAlmostEqual(result["spam_prob"] + result["ham_prob"], 100.0, places=0)

    def test_obvious_spam(self):
        result = self.clf.predict("FREE PRIZE WINNER CLICK NOW URGENT CASH")
        self.assertTrue(result["is_spam"])

    def test_obvious_ham(self):
        result = self.clf.predict("meeting agenda project report schedule team")
        self.assertFalse(result["is_spam"])

    def test_evaluate_returns_metrics(self):
        metrics = self.clf.evaluate(ALL_TEXTS, ALL_LABELS)
        self.assertIn("accuracy", metrics)
        self.assertIn("precision", metrics)
        self.assertIn("recall", metrics)
        self.assertIn("f1_score", metrics)
        self.assertIn("confusion_matrix", metrics)

    def test_predict_before_train_raises(self):
        fresh = SpamClassifier()
        with self.assertRaises(RuntimeError):
            fresh.predict("test email")

    def test_svm_pipeline(self):
        svm_clf = SpamClassifier(classifier_type="svm", max_features=200)
        svm_clf.train(ALL_TEXTS, ALL_LABELS)
        result = svm_clf.predict("free prize winner click now")
        self.assertIn("label", result)

    def test_model_save_and_load(self, tmp_path="/tmp/test_spam_model.pkl"):
        self.clf.save_model(tmp_path)
        loaded = SpamClassifier.load_model(tmp_path)
        result = loaded.predict("FREE prize winner!")
        self.assertIn("label", result)
        os.remove(tmp_path)


if __name__ == "__main__":
    unittest.main(verbosity=2)
