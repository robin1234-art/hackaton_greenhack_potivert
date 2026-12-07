"""MLP heads on word + character TF-IDF alone, without embeddings.

    uv run --group bench python -m notebooks.explore_mlp_tfidf

Compares, on the benchmark's 5 CV folds (the holdout is never read):

- the LinearSVC on the full TF-IDF of explore_tfidf_embedding.tfidf (reference);
- an MLP on that TF-IDF reduced to 300 dense columns by TruncatedSVD;
- a LinearSVC and MLPs on a TF-IDF capped at 15,000 word and 15,000 character
  columns, fed sparse: the full 234,000 columns are too many for an MLP.
"""

import time

import numpy as np
import scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from benchmark.data import load_rows
from notebooks.explore_mlp import mlp
from notebooks.explore_tfidf_embedding import tfidf


def capped_tfidf(texts_train, texts_test, max_features=15_000):
    words = TfidfVectorizer(
        ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=max_features
    )
    chars = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(2, 5),
        min_df=3,
        sublinear_tf=True,
        max_features=max_features,
    )
    X_train = sp.hstack(
        [words.fit_transform(texts_train), chars.fit_transform(texts_train)]
    ).tocsr()
    X_test = sp.hstack([words.transform(texts_test), chars.transform(texts_test)])
    return X_train, X_test.tocsr()


def main():
    cv, _ = load_rows()  # the holdout stays unread
    texts = np.array([row["text"] for row in cv], dtype=object)
    y = np.array([row["label"] for row in cv])
    langs = np.array([row["lang"] for row in cv])
    split = np.array([row["split"] for row in cv])

    results: dict[str, list] = {}
    seconds: dict[str, float] = {}

    def record(name, test, predictions, started):
        seconds[name] = seconds.get(name, 0.0) + time.perf_counter() - started
        correct = predictions == y[test]
        lang = langs[test]
        per_lang = [correct[lang == code].mean() for code in sorted(set(lang))]
        results.setdefault(name, []).append(
            (
                correct.mean(),
                correct[lang == "en"].mean(),
                correct[lang != "en"].mean(),
                np.mean(per_lang),
            )
        )

    for fold in sorted(set(split)):
        train, test = split != fold, split == fold
        t_a, t_b, y_a = texts[train], texts[test], y[train]

        t = time.perf_counter()
        X_a, X_b = tfidf(t_a, t_b)
        record("tfidf svc", test, LinearSVC(C=0.5).fit(X_a, y_a).predict(X_b), t)

        t = time.perf_counter()
        svd = TruncatedSVD(300, random_state=0)
        S_a, S_b = svd.fit_transform(X_a), svd.transform(X_b)
        scaler = StandardScaler().fit(S_a)
        S_a, S_b = scaler.transform(S_a), scaler.transform(S_b)
        svd_time = time.perf_counter() - t
        for alpha in (1e-3, 1e-2):
            t = time.perf_counter() - svd_time
            net = mlp((512,), alpha).fit(S_a, y_a)
            record(f"svd300 mlp 512 a={alpha:g}", test, net.predict(S_b), t)

        t = time.perf_counter()
        C_a, C_b = capped_tfidf(t_a, t_b)
        cap_time = time.perf_counter() - t
        t = time.perf_counter() - cap_time
        record("tfidf30k svc", test, LinearSVC(C=0.5).fit(C_a, y_a).predict(C_b), t)
        for alpha in (1e-4, 1e-3):
            t = time.perf_counter() - cap_time
            net = mlp((128,), alpha).fit(C_a, y_a)
            record(f"tfidf30k mlp 128 a={alpha:g}", test, net.predict(C_b), t)
        print(f"fold {fold} done", flush=True)

    header = f"{'model':<30} {'acc':>6} {'std':>6} {'en':>6} {'other':>6}"
    print(f"\n{header} {'by lang':>7} {'s/5 folds':>9}")
    for name, rows in sorted(results.items(), key=lambda kv: -np.mean(kv[1], 0)[0]):
        acc, en, other, balanced = np.mean(rows, axis=0)
        std = np.std([r[0] for r in rows])
        print(
            f"{name:<30} {acc:6.4f} {std:6.4f} {en:6.4f} {other:6.4f} "
            f"{balanced:7.4f} {seconds[name]:9.0f}"
        )


if __name__ == "__main__":
    main()
