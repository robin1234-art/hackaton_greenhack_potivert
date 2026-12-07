"""Word and character n-gram TF-IDF with a linear SVM, CPU only."""

import pickle

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline, make_union
from sklearn.svm import LinearSVC

CONFIG = {
    "name": "tfidf_word_char_svc",
    "word_ngram_range": [1, 2],
    "word_min_df": 2,
    "char_ngram_range": [2, 5],
    "char_min_df": 3,
    "C": 0.5,
}


def build(config):
    # Words carry the vocabulary; character n-grams resist typos and inflections
    # and share pieces across the six languages.
    return make_pipeline(
        make_union(
            TfidfVectorizer(
                ngram_range=tuple(config["word_ngram_range"]),
                min_df=config["word_min_df"],
                sublinear_tf=True,
            ),
            TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=tuple(config["char_ngram_range"]),
                min_df=config["char_min_df"],
                sublinear_tf=True,
            ),
        ),
        LinearSVC(C=config["C"]),
    )


def save(model, directory):
    with (directory / "model.pkl").open("wb") as file:
        pickle.dump(model, file)


def load(config, directory):
    # Only ever load a file that save() wrote: unpickling can run any code.
    with (directory / "model.pkl").open("rb") as file:
        return pickle.load(file)
