"""Compare TF-IDF variants with one classifier, LinearSVC(C=0.5).

    uv run --group bench python -m notebooks.explore_vectorizers
    uv run --group bench python -m notebooks.explore_vectorizers "word 1-3" base

Pass variant names to run only those (about 1 to 2.5 minutes each on a laptop).
Holdout rows are never read. Results and conclusions: notebooks/README.md.
"""

import sys
import time

import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder
from sklearn.svm import LinearSVC

from benchmark.data import load_rows


def words(**options):
    return TfidfVectorizer(
        **{"ngram_range": (1, 2), "min_df": 2, "sublinear_tf": True, **options}
    )


def chars(**options):
    defaults = {"analyzer": "char_wb", "ngram_range": (2, 5), "min_df": 3}
    return TfidfVectorizer(**{**defaults, "sublinear_tf": True, **options})


# Each variant returns the vectorizers whose columns are put side by side.
VARIANTS = {
    "base": lambda: [words(), chars()],
    "chars only": lambda: [chars()],
    "words only": lambda: [words()],
    "word 1-3": lambda: [words(ngram_range=(1, 3)), chars()],
    "char_wb 1-6": lambda: [words(), chars(ngram_range=(1, 6))],
    "char 2-6 (across words)": lambda: [
        words(),
        chars(analyzer="char", ngram_range=(2, 6)),
    ],
    "strip accents": lambda: [
        words(strip_accents="unicode"),
        chars(strip_accents="unicode"),
    ],
    "word min_df=1": lambda: [words(min_df=1), chars()],
    "max_df=0.5": lambda: [words(max_df=0.5), chars(max_df=0.5)],
    "base + char 3-6": lambda: [
        words(),
        chars(),
        chars(analyzer="char", ngram_range=(3, 6)),
    ],
    "base + per-language copy": lambda: [words(), chars()],
}
# Feature augmentation (Daumé III, 2007): shared columns plus a copy that is
# active only for the prompt's detected language, so each language can get its
# own weights.
PER_LANGUAGE = {"base + per-language copy"}


def per_language(X, langs, encoder):
    onehot = encoder.transform(langs.reshape(-1, 1)).tocsr()
    copies = [X.multiply(onehot[:, [i]]).tocsr() for i in range(onehot.shape[1])]
    return sp.hstack([X, *copies]).tocsr()


def main():
    cv, _ = load_rows()  # the holdout stays unread
    texts = np.array([row["text"] for row in cv], dtype=object)
    y = np.array([row["label"] for row in cv])
    langs = np.array([row["lang"] for row in cv])
    split = np.array([row["split"] for row in cv])
    chosen = sys.argv[1:] or list(VARIANTS)

    print(f"{'variant':<26} {'acc':>6} {'std':>6} {'en':>6} {'other':>6} columns")
    for name in chosen:
        accuracy, english, other = [], [], []
        start = time.perf_counter()
        for fold in sorted(set(split)):
            train, test = split != fold, split == fold
            vectorizers = VARIANTS[name]()
            X_train = sp.hstack(
                [v.fit_transform(texts[train]) for v in vectorizers]
            ).tocsr()
            X_test = sp.hstack([v.transform(texts[test]) for v in vectorizers]).tocsr()
            if name in PER_LANGUAGE:
                encoder = OneHotEncoder(handle_unknown="ignore")
                encoder.fit(langs[train].reshape(-1, 1))
                X_train = per_language(X_train, langs[train], encoder)
                X_test = per_language(X_test, langs[test], encoder)
            model = LinearSVC(C=0.5).fit(X_train, y[train])
            correct = model.predict(X_test) == y[test]
            is_english = langs[test] == "en"
            accuracy.append(correct.mean())
            english.append(correct[is_english].mean())
            other.append(correct[~is_english].mean())
        print(
            f"{name:<26} {np.mean(accuracy):6.4f} {np.std(accuracy):6.4f} "
            f"{np.mean(english):6.4f} {np.mean(other):6.4f} {X_train.shape[1]:>8} "
            f"({time.perf_counter() - start:.0f} s)",
            flush=True,
        )


if __name__ == "__main__":
    main()
