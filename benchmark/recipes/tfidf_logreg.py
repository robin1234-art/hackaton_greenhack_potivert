"""Baseline: character n-gram TF-IDF and logistic regression, CPU only."""

import pickle

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

CONFIG = {"name": "tfidf_logreg", "ngram_range": [2, 5], "min_df": 2, "C": 10.0}


def build(config):
    # A scikit-learn pipeline already has fit(texts, labels) and predict(texts).
    return make_pipeline(
        TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=tuple(config["ngram_range"]),
            min_df=config["min_df"],
            sublinear_tf=True,
        ),
        LogisticRegression(C=config["C"], max_iter=1000),
    )


def save(model, directory):
    with (directory / "model.pkl").open("wb") as file:
        pickle.dump(model, file)


def load(config, directory):
    # Only ever load a file that save() wrote: unpickling can run any code.
    with (directory / "model.pkl").open("rb") as file:
        return pickle.load(file)
