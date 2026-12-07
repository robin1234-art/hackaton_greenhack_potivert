"""MLP heads on frozen multilingual embeddings, alone, with TF-IDF, and stacked.

    uv run --group bench python -m notebooks.explore_mlp
    uv run --group bench python -m notebooks.explore_mlp \
        intfloat/multilingual-e5-small

Compares, on the benchmark's 5 CV folds (the holdout is never read):

- the TF-IDF LinearSVC and a logistic regression on the embedding (references);
- MLPs on the embedding;
- an MLP on the TF-IDF reduced by TruncatedSVD next to the embedding;
- stacking as in benchmark/recipes/tfidf_emb_ensemble.py (feat/ensemble):
  svc + emb_lr + knn, then + mlp, then + the prompt's language.

Embeddings come from the cache of notebooks/explore_tfidf_embedding.py.
"""

import sys
import time

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from benchmark.data import load_rows
from notebooks.explore_tfidf_embedding import DEFAULT_ENCODER, embed, tfidf

LANGS = ["de", "en", "es", "fr", "it", "nl"]


def mlp(hidden, alpha, seed=0):
    return MLPClassifier(
        hidden_layer_sizes=hidden,
        alpha=alpha,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=5,
        max_iter=200,
        random_state=seed,
    )


def knn_scores(E_index, y_index, E_query, k=15):
    """Similarity-weighted share of unsafe prompts among the k nearest, minus 0.5."""
    out = []
    for start in range(0, len(E_query), 1024):
        sims = E_query[start : start + 1024] @ E_index.T
        top = np.argpartition(-sims, k, axis=1)[:, :k]
        w = np.clip(np.take_along_axis(sims, top, axis=1), 0, None) + 1e-8
        out.append((y_index[top] * w).sum(1) / w.sum(1))
    return np.concatenate(out) - 0.5


def base_scores(texts_a, E_a, y_a, texts_b, E_b):
    """Scores of the four base models fitted on a, for b: svc, emb_lr, knn, mlp."""
    X_a, X_b = tfidf(texts_a, texts_b)
    svc = LinearSVC(C=0.5).fit(X_a, y_a)
    lr = LogisticRegression(C=10, max_iter=3000).fit(E_a, y_a)
    net = mlp((256,), 1e-3).fit(E_a, y_a)
    p = np.clip(net.predict_proba(E_b)[:, 1], 1e-6, 1 - 1e-6)
    return np.column_stack(
        [
            svc.decision_function(X_b),
            lr.decision_function(E_b),
            knn_scores(E_a, y_a.astype(np.float32), E_b),
            np.log(p / (1 - p)),
        ]
    )


def lang_features(scores, lang):
    """One-hot language, and each score again for English prompts only."""
    onehot = np.column_stack([lang == code for code in LANGS]).astype(float)
    is_en = (lang == "en").astype(float)[:, None]
    return np.hstack([scores, onehot, scores * is_en])


def main():
    encoder_name = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_ENCODER
    cv, _ = load_rows()  # the holdout stays unread
    texts = np.array([row["text"] for row in cv], dtype=object)
    y = np.array([row["label"] for row in cv])
    langs = np.array([row["lang"] for row in cv])
    split = np.array([row["split"] for row in cv])
    E = embed(encoder_name, list(texts)).astype(np.float32)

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
        t_a, t_b, E_a, E_b, y_a = texts[train], texts[test], E[train], E[test], y[train]

        t = time.perf_counter()
        X_a, X_b = tfidf(t_a, t_b)
        record("tfidf svc", test, LinearSVC(C=0.5).fit(X_a, y_a).predict(X_b), t)

        t = time.perf_counter()
        lr = LogisticRegression(C=10, max_iter=3000).fit(E_a, y_a)
        record("emb logreg C=10", test, lr.predict(E_b), t)

        for hidden in ((256,), (512,), (512, 128)):
            for alpha in (1e-4, 1e-3, 1e-2):
                t = time.perf_counter()
                net = mlp(hidden, alpha).fit(E_a, y_a)
                name = f"emb mlp {'-'.join(map(str, hidden))} a={alpha:g}"
                record(name, test, net.predict(E_b), t)

        # One MLP sees both: TF-IDF reduced to dense columns, next to the embedding.
        t = time.perf_counter()
        svd = TruncatedSVD(300, random_state=0)
        S_a, S_b = svd.fit_transform(X_a), svd.transform(X_b)
        scaler = StandardScaler().fit(S_a)
        # Scale the SVD columns to the embedding's overall norm (about 1).
        S_a = scaler.transform(S_a) / np.sqrt(S_a.shape[1])
        S_b = scaler.transform(S_b) / np.sqrt(S_b.shape[1])
        svd_time = time.perf_counter() - t
        for alpha in (1e-4, 1e-3):
            t = time.perf_counter() - svd_time
            net = mlp((512,), alpha).fit(np.hstack([S_a, E_a]), y_a)
            name = f"svd300+emb mlp 512 a={alpha:g}"
            record(name, test, net.predict(np.hstack([S_b, E_b])), t)

        # Stacking: out-of-fold scores inside the training fold, then a meta model.
        t = time.perf_counter()
        oof = np.zeros((train.sum(), 4))
        inner = StratifiedKFold(3, shuffle=True, random_state=0)
        for a, b in inner.split(t_a, y_a):
            oof[b] = base_scores(t_a[a], E_a[a], y_a[a], t_a[b], E_a[b])
        S_test = base_scores(t_a, E_a, y_a, t_b, E_b)
        stack_time = time.perf_counter() - t
        lang_a, lang_b = langs[train], langs[test]
        variants = {
            "stack svc+lr+knn": (
                oof[:, :3],
                S_test[:, :3],
            ),
            "stack svc+lr+knn+mlp": (oof, S_test),
            "stack svc+lr+knn+mlp+lang": (
                lang_features(oof, lang_a),
                lang_features(S_test, lang_b),
            ),
            "stack svc+mlp+knn+lang": (
                lang_features(oof[:, [0, 2, 3]], lang_a),
                lang_features(S_test[:, [0, 2, 3]], lang_b),
            ),
        }
        for name, (F_a, F_b) in variants.items():
            t = time.perf_counter() - stack_time
            meta = LogisticRegression(max_iter=1000).fit(F_a, y_a)
            record(name, test, meta.predict(F_b), t)
        print(f"fold {fold} done", flush=True)

    print(f"\nencoder: {encoder_name}")
    header = f"{'model':<30} {'acc':>6} {'std':>6} {'en':>6} {'other':>6}"
    print(f"{header} {'by lang':>7} {'s/5 folds':>9}")
    for name, rows in sorted(results.items(), key=lambda kv: -np.mean(kv[1], 0)[0]):
        acc, en, other, balanced = np.mean(rows, axis=0)
        std = np.std([r[0] for r in rows])
        print(
            f"{name:<30} {acc:6.4f} {std:6.4f} {en:6.4f} {other:6.4f} "
            f"{balanced:7.4f} {seconds[name]:9.0f}"
        )


if __name__ == "__main__":
    main()
