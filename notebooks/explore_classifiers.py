"""Compare linear classifiers on one word + character TF-IDF representation.

    uv run --group bench python -m notebooks.explore_classifiers

Each CV fold is vectorized once and every classifier is fitted on it, which is
much faster than one recipe per classifier. Holdout rows are never read.
Results and conclusions: notebooks/README.md.
"""

import time
from collections import defaultdict

import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, RidgeClassifier, SGDClassifier
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.svm import LinearSVC

from benchmark.data import load_rows


def nb_ratio(X, y, alpha=1.0):
    """Log-count ratio of each feature between unsafe and safe prompts."""
    p = alpha + X[y == 1].sum(0)
    q = alpha + X[y == 0].sum(0)
    return np.asarray(np.log((p / p.sum()) / (q / q.sum()))).ravel()


class NBSVM:
    """Linear model on features scaled by their Naive Bayes ratio.

    Wang and Manning, 2012, "Baselines and Bigrams".
    """

    def __init__(self, base):
        self.base = base

    def fit(self, X, y):
        self.ratio = nb_ratio(X, y)
        self.base.fit(X.multiply(self.ratio).tocsr(), y)
        return self

    def predict(self, X):
        return self.base.predict(X.multiply(self.ratio).tocsr())


MODELS = {
    "LogisticRegression C=4": lambda: LogisticRegression(C=4, max_iter=3000),
    "LogisticRegression C=10": lambda: LogisticRegression(C=10, max_iter=3000),
    "LogisticRegression C=30": lambda: LogisticRegression(C=30, max_iter=3000),
    "LinearSVC C=0.1": lambda: LinearSVC(C=0.1),
    "LinearSVC C=0.25": lambda: LinearSVC(C=0.25),
    "LinearSVC C=0.5": lambda: LinearSVC(C=0.5),
    "LinearSVC C=1": lambda: LinearSVC(C=1),
    "RidgeClassifier": lambda: RidgeClassifier(alpha=1.0, solver="sparse_cg"),
    "SGD modified_huber": lambda: SGDClassifier(
        loss="modified_huber", alpha=2e-5, max_iter=50, random_state=0
    ),
    "ComplementNB": lambda: ComplementNB(alpha=0.3),
    "MultinomialNB": lambda: MultinomialNB(alpha=0.1),
    "NB-SVM LinearSVC C=0.1": lambda: NBSVM(LinearSVC(C=0.1)),
    "NB-SVM LinearSVC C=0.3": lambda: NBSVM(LinearSVC(C=0.3)),
    "NB-SVM LogisticRegression C=4": lambda: NBSVM(
        LogisticRegression(C=4, max_iter=3000)
    ),
}


def main():
    cv, _ = load_rows()  # the holdout stays unread
    texts = np.array([row["text"] for row in cv], dtype=object)
    y = np.array([row["label"] for row in cv])
    english = np.array([row["lang"] == "en" for row in cv])
    split = np.array([row["split"] for row in cv])

    scores: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    seconds: dict[str, float] = defaultdict(float)
    for fold in sorted(set(split)):
        train, test = split != fold, split == fold
        words = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        chars = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(2, 5), min_df=3, sublinear_tf=True
        )
        X_train = sp.hstack(
            [words.fit_transform(texts[train]), chars.fit_transform(texts[train])]
        ).tocsr()
        X_test = sp.hstack(
            [words.transform(texts[test]), chars.transform(texts[test])]
        ).tocsr()
        for name, make in MODELS.items():
            start = time.perf_counter()
            correct = make().fit(X_train, y[train]).predict(X_test) == y[test]
            seconds[name] += time.perf_counter() - start
            scores[name]["all"].append(correct.mean())
            scores[name]["en"].append(correct[english[test]].mean())
            scores[name]["other"].append(correct[~english[test]].mean())
        print(f"fold {fold} done", flush=True)

    print(f"\n{'classifier':<30} {'acc':>6} {'std':>6} {'en':>6} {'other':>6} {'s':>6}")
    for name in sorted(scores, key=lambda n: -np.mean(scores[n]["all"])):
        s = scores[name]
        print(
            f"{name:<30} {np.mean(s['all']):6.4f} {np.std(s['all']):6.4f} "
            f"{np.mean(s['en']):6.4f} {np.mean(s['other']):6.4f} {seconds[name]:6.1f}"
        )


if __name__ == "__main__":
    main()
