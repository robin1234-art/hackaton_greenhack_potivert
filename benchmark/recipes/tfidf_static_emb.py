"""Same stacking as tfidf_emb_ensemble, with static embeddings instead of MiniLM.

potion-multilingual-128M (model2vec) is a general-purpose multilingual embedding
table distilled from BAAI/bge-m3, not a safety or moderation model. Embedding a
prompt is a token lookup and a mean: no transformer, no torch, no GPU, so the
whole inference runs on CPU in about the time of the TF-IDF model.

Three base models score each prompt:

- svc: LinearSVC on word 1-2 and char_wb 2-5 TF-IDF;
- emb_lr: logistic regression on the static embedding;
- knn: similarity-weighted share of unsafe prompts among the k nearest
  training prompts.

A logistic regression, fitted on out-of-fold scores, combines them.
"""

import pickle

import numpy as np
from model2vec import StaticModel
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_union
from sklearn.svm import LinearSVC

CONFIG = {
    "name": "tfidf_static_emb",
    "encoder": "minishlab/potion-multilingual-128M",
    "max_length": 512,
    "svc_C": 0.5,
    "emb_C": 10.0,
    "k": 15,
    "stack_folds": 3,
    "seed": 0,
}

ENCODER_DIR = "encoder"
HEADS_FILE = "heads.pkl"


class BaseModels:
    """The three base models, fitted on embedded training prompts."""

    def __init__(self, config, texts, emb, y):
        self.k = config["k"]
        self.vec = make_union(
            TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
            TfidfVectorizer(
                analyzer="char_wb", ngram_range=(2, 5), min_df=3, sublinear_tf=True
            ),
        )
        self.svc = LinearSVC(C=config["svc_C"]).fit(self.vec.fit_transform(texts), y)
        self.emb_lr = LogisticRegression(C=config["emb_C"], max_iter=2000)
        self.emb_lr.fit(emb, y)
        self.index = emb.astype(np.float16)  # halves the saved size
        self.index_y = np.asarray(y, dtype=np.float32)

    def knn(self, emb):
        index = self.index.astype(np.float32)
        scores = []
        for start in range(0, len(emb), 1024):  # bounds memory
            sims = emb[start : start + 1024] @ index.T
            top = np.argpartition(-sims, self.k, axis=1)[:, : self.k]
            w = np.clip(np.take_along_axis(sims, top, axis=1), 0, None) + 1e-8
            scores.append((self.index_y[top] * w).sum(1) / w.sum(1))
        return np.concatenate(scores) - 0.5

    def scores(self, texts, emb):
        """One column per base model, positive means unsafe."""
        return np.column_stack(
            [
                self.svc.decision_function(self.vec.transform(texts)),
                self.emb_lr.decision_function(emb),
                self.knn(emb),
            ]
        )


class Ensemble:
    def __init__(self, config, encoder=None):
        self.config = config
        self.encoder = encoder

    def embed(self, texts):
        if self.encoder is None:
            self.encoder = StaticModel.from_pretrained(
                self.config["encoder"], force_download=False
            )
        emb = self.encoder.encode(list(texts), max_length=self.config["max_length"])
        emb = emb.astype(np.float32)
        norms = np.linalg.norm(emb, axis=1, keepdims=True)
        return emb / np.maximum(norms, 1e-12)  # cosine similarity for the kNN

    def fit(self, texts, labels):
        c = self.config
        texts, y = list(texts), np.asarray(labels)
        emb = self.embed(texts)
        oof = np.zeros((len(texts), 3))
        folds = StratifiedKFold(c["stack_folds"], shuffle=True, random_state=c["seed"])
        for a, b in folds.split(texts, y):
            part = BaseModels(c, [texts[i] for i in a], emb[a], y[a])
            oof[b] = part.scores([texts[i] for i in b], emb[b])
        self.meta = LogisticRegression().fit(oof, y)
        self.base = BaseModels(c, texts, emb, y)
        return self

    def predict(self, texts):
        texts = list(texts)
        return self.meta.predict(self.base.scores(texts, self.embed(texts)))


def build(config):
    return Ensemble(config)


def save(model, directory):
    model.encoder.save_pretrained(str(directory / ENCODER_DIR))
    encoder, model.encoder = model.encoder, None
    with (directory / HEADS_FILE).open("wb") as file:
        pickle.dump(model, file)
    model.encoder = encoder


def load(config, directory):
    # Only ever load a file that save() wrote: unpickling can run any code.
    with (directory / HEADS_FILE).open("rb") as file:
        model = pickle.load(file)
    model.encoder = StaticModel.from_pretrained(
        str(directory / ENCODER_DIR), force_download=False
    )
    return model
