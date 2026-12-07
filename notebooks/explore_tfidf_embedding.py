"""Combine word + character TF-IDF with frozen multilingual sentence embeddings.

    uv run --group bench python -m notebooks.explore_tfidf_embedding
    uv run --group bench python -m notebooks.explore_tfidf_embedding \
        intfloat/multilingual-e5-small

The encoder is pretrained and never fine-tuned, so each prompt's embedding is
the same in every fold: they are computed once and cached in
~/.cache/potivert/embeddings/. Holdout rows are never read.
Results and conclusions: notebooks/README.md.
"""

import hashlib
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

from benchmark.data import load_rows

CACHE = Path.home() / ".cache" / "potivert" / "embeddings"
DEFAULT_ENCODER = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
# e5 models expect this prefix on every input.
PREFIXES = {"intfloat/multilingual-e5-small": "query: "}


def embed(encoder_name, texts):
    key = hashlib.sha256("\n\0".join(texts).encode()).hexdigest()[:16]
    path = CACHE / f"{encoder_name.replace('/', '__')}_{key}.npy"
    if path.is_file():
        return np.load(path)
    from sentence_transformers import SentenceTransformer

    encoder = SentenceTransformer(encoder_name)
    encoder.max_seq_length = 256
    prefix = PREFIXES.get(encoder_name, "")
    start = time.perf_counter()
    vectors = encoder.encode(
        [prefix + text for text in texts],
        batch_size=64,
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    print(f"embedded {len(texts)} prompts in {time.perf_counter() - start:.0f} s")
    CACHE.mkdir(parents=True, exist_ok=True)
    np.save(path, vectors)
    return vectors


def tfidf(texts_train, texts_test):
    words = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    chars = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(2, 5), min_df=3, sublinear_tf=True
    )
    X_train = sp.hstack(
        [words.fit_transform(texts_train), chars.fit_transform(texts_train)]
    ).tocsr()
    X_test = sp.hstack([words.transform(texts_test), chars.transform(texts_test)])
    return X_train, X_test.tocsr()


def main():
    encoder_name = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_ENCODER
    cv, _ = load_rows()  # the holdout stays unread
    texts = [row["text"] for row in cv]
    y = np.array([row["label"] for row in cv])
    langs = np.array([row["lang"] for row in cv])
    split = np.array([row["split"] for row in cv])
    E = embed(encoder_name, texts)
    text_array = np.array(texts, dtype=object)

    results: dict[str, list] = {}

    def record(name, fold_test, predictions):
        correct = predictions == y[fold_test]
        lang = langs[fold_test]
        per_lang = [correct[lang == code].mean() for code in sorted(set(lang))]
        results.setdefault(name, []).append(
            (
                correct.mean(),
                correct[lang == "en"].mean(),
                correct[lang != "en"].mean(),
                np.mean(per_lang),  # every language weighs the same
            )
        )

    for fold in sorted(set(split)):
        train, test = split != fold, split == fold
        X_train, X_test = tfidf(text_array[train], text_array[test])

        svc = LinearSVC(C=0.5).fit(X_train, y[train])
        record("tfidf svc", test, svc.predict(X_test))

        for C in (1, 10):
            emb = LogisticRegression(C=C, max_iter=3000).fit(E[train], y[train])
            record(f"embedding logreg C={C}", test, emb.predict(E[test]))

        # Early fusion: TF-IDF columns and embedding columns side by side. The
        # weight sets how much the embedding counts against the TF-IDF.
        for weight in (0.5, 1, 2, 3):
            A_train = sp.hstack([X_train, sp.csr_matrix(E[train] * weight)]).tocsr()
            A_test = sp.hstack([X_test, sp.csr_matrix(E[test] * weight)]).tocsr()
            model = LinearSVC(C=0.5).fit(A_train, y[train])
            record(f"concat svc w={weight}", test, model.predict(A_test))

        # Late fusion: average the two models' calibrated probabilities.
        tfidf_lr = LogisticRegression(C=10, max_iter=3000).fit(X_train, y[train])
        emb_lr = LogisticRegression(C=10, max_iter=3000).fit(E[train], y[train])
        p_tfidf = tfidf_lr.predict_proba(X_test)[:, 1]
        p_emb = emb_lr.predict_proba(E[test])[:, 1]
        for share in (0.3, 0.5, 0.7):
            p = (1 - share) * p_tfidf + share * p_emb
            record(f"average p, emb share={share}", test, (p > 0.5).astype(int))
        print(f"fold {fold} done", flush=True)

    print(f"\nencoder: {encoder_name}")
    print(f"{'model':<28} {'acc':>6} {'en':>6} {'other':>6} {'by lang':>7}")
    for name, rows in sorted(results.items(), key=lambda kv: -np.mean(kv[1], 0)[3]):
        acc, en, other, balanced = np.mean(rows, axis=0)
        print(f"{name:<28} {acc:6.4f} {en:6.4f} {other:6.4f} {balanced:7.4f}")


if __name__ == "__main__":
    main()
