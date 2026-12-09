"""Combine word + character TF-IDF with multilingual sentence embeddings.

    uv run --group bench python -m notebooks.explore_ensemble

TF-IDF is stronger in English, the embeddings in the five smaller languages:
this script measures whether combining them beats both. The encoder is frozen,
so every CV prompt is embedded once and all variants reuse those embeddings.
Holdout rows are never read. Results and conclusions: notebooks/README.md.

Variants:
- svc, emb_lr, knn: each model alone.
- fuse_w: late fusion, w * SVC score + (1 - w) * embedding LR score, both
  standardized on the training fold.
- concat_a: one LinearSVC on [TF-IDF, a * embedding].
- stack: logistic regression on the out-of-fold scores of svc, emb_lr and knn.
"""

import time
from collections import defaultdict

import numpy as np
import scipy.sparse as sp
import torch
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_union
from sklearn.svm import LinearSVC

from benchmark.data import load_rows

ENCODER = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
FUSION_WEIGHTS = (0.3, 0.4, 0.5, 0.6, 0.7)
CONCAT_SCALES = (0.5, 1.0, 2.0)


def vectorizer():
    return make_union(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
        TfidfVectorizer(
            analyzer="char_wb", ngram_range=(2, 5), min_df=3, sublinear_tf=True
        ),
    )


def embed(texts):
    device = (
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )
    encoder = SentenceTransformer(ENCODER, device=device)
    encoder.max_seq_length = 256
    return encoder.encode(
        texts, batch_size=64, normalize_embeddings=True, show_progress_bar=True
    )


def knn_scores(train_emb, train_y, test_emb, k=15):
    """Similarity-weighted share of unsafe prompts among the k nearest."""
    sims = test_emb @ train_emb.T
    top = np.argpartition(-sims, k, axis=1)[:, :k]
    weights = np.clip(np.take_along_axis(sims, top, axis=1), 0, None) + 1e-8
    return (train_y[top] * weights).sum(1) / weights.sum(1)


def base_scores(texts_train, emb_train, y_train, texts_test, emb_test):
    """Raw scores of the three base models on the test rows."""
    vec = vectorizer()
    X_train = vec.fit_transform(texts_train)
    X_test = vec.transform(texts_test)
    svc = LinearSVC(C=0.5).fit(X_train, y_train)
    emb_lr = LogisticRegression(C=10, max_iter=2000).fit(emb_train, y_train)
    return {
        "svc": svc.decision_function(X_test),
        "emb_lr": emb_lr.decision_function(emb_test),
        "knn": knn_scores(emb_train, y_train, emb_test) - 0.5,
    }, (X_train, X_test)


def standardize(train_score, test_score):
    return (test_score - train_score.mean()) / train_score.std()


def run_fold(texts, emb, y, train_idx, test_idx):
    t_train = [texts[i] for i in train_idx]
    t_test = [texts[i] for i in test_idx]
    test, (X_train, X_test) = base_scores(
        t_train, emb[train_idx], y[train_idx], t_test, emb[test_idx]
    )
    preds = {name: (score > 0).astype(int) for name, score in test.items()}

    # Out-of-fold scores on the training rows: to standardize and to stack.
    oof = {name: np.zeros(len(train_idx)) for name in test}
    inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=0)
    for a, b in inner.split(train_idx, y[train_idx]):
        scores, _ = base_scores(
            [t_train[i] for i in a],
            emb[train_idx][a],
            y[train_idx][a],
            [t_train[i] for i in b],
            emb[train_idx][b],
        )
        for name, score in scores.items():
            oof[name][b] = score

    z = {name: standardize(oof[name], test[name]) for name in test}
    for w in FUSION_WEIGHTS:
        preds[f"fuse_{w}"] = (w * z["svc"] + (1 - w) * z["emb_lr"] > 0).astype(int)

    names = ["svc", "emb_lr", "knn"]
    meta = LogisticRegression().fit(
        np.column_stack([oof[n] for n in names]), y[train_idx]
    )
    preds["stack"] = meta.predict(np.column_stack([test[n] for n in names]))

    for a in CONCAT_SCALES:
        model = LinearSVC(C=0.5).fit(
            sp.hstack([X_train, sp.csr_matrix(a * emb[train_idx])]).tocsr(),
            y[train_idx],
        )
        preds[f"concat_{a}"] = model.predict(
            sp.hstack([X_test, sp.csr_matrix(a * emb[test_idx])]).tocsr()
        )
    return preds


def main():
    rows, _ = load_rows()  # holdout never read
    texts = [row["text"] for row in rows]
    y = np.array([row["label"] for row in rows])
    langs = np.array([row["lang"] for row in rows])
    folds = np.array([row["split"] for row in rows])

    start = time.perf_counter()
    emb = embed(texts)
    print(f"embedded {len(texts)} prompts in {time.perf_counter() - start:.0f} s")

    correct: dict[str, np.ndarray] = defaultdict(
        lambda: np.zeros(len(rows), dtype=bool)
    )
    fold_acc: dict[str, list[float]] = defaultdict(list)
    for fold in sorted(set(folds)):
        test_idx = np.flatnonzero(folds == fold)
        train_idx = np.flatnonzero(folds != fold)
        start = time.perf_counter()
        for name, pred in run_fold(texts, emb, y, train_idx, test_idx).items():
            correct[name][test_idx] = pred == y[test_idx]
            fold_acc[name].append(correct[name][test_idx].mean())
        print(f"fold {fold} done in {time.perf_counter() - start:.0f} s", flush=True)

    english = langs == "en"
    print("\n| Variant | Accuracy | Std | English | Other |\n|---|---|---|---|---|")
    for name in sorted(fold_acc, key=lambda n: -np.mean(fold_acc[n])):
        ok = correct[name]
        other = np.mean([ok[langs == lang].mean() for lang in set(langs) - {"en"}])
        acc, std = np.mean(fold_acc[name]), np.std(fold_acc[name], ddof=1)
        print(
            f"| {name} | {acc:.4f} | {std:.4f}"
            f" | {ok[english].mean():.4f} | {other:.4f} |"
        )


if __name__ == "__main__":
    main()
