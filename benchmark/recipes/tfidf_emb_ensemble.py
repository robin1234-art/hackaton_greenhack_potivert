"""Stack word + character TF-IDF with multilingual sentence embeddings.

TF-IDF is stronger in English, the frozen MiniLM embeddings in the five smaller
languages. Three base models score each prompt:

- svc: LinearSVC on word 1-2 and char_wb 2-5 TF-IDF;
- emb_lr: logistic regression on the embedding;
- knn: similarity-weighted share of unsafe prompts among the k nearest
  training prompts.

A logistic regression combines the three scores. It is fitted on out-of-fold
scores of the training set, so it learns how far to trust each model on
prompts it has not seen. Other ways to combine them, and why this one won:
notebooks/explore_ensemble.py and notebooks/README.md.
"""

import pickle

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_union
from sklearn.svm import LinearSVC

CONFIG = {
    "name": "tfidf_emb_ensemble",
    "encoder": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    # 5.5 % of prompts exceed 128 tokens; cutting them costs no accuracy in CV
    # (0.8712 against 0.8702 at 256) and saves encoding time.
    "max_seq_length": 128,
    "batch_size": 128,
    "svc_C": 0.5,
    "emb_C": 10.0,
    "k": 15,
    "stack_folds": 3,
    "seed": 0,
}

ENCODER_DIR = "encoder"
HEADS_FILE = "heads.pkl"


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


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
        device = "cuda" if torch.cuda.is_available() else "cpu"
        index = torch.from_numpy(self.index).to(device).float()
        index_y = torch.from_numpy(self.index_y).to(device)
        query = torch.from_numpy(np.ascontiguousarray(emb, np.float32)).to(device)
        scores = []
        for start in range(0, len(query), 1024):  # bounds memory
            sims = query[start : start + 1024] @ index.T
            top_sims, top = sims.topk(self.k, dim=1)
            w = top_sims.clamp(min=0) + 1e-8
            scores.append((index_y[top] * w).sum(1) / w.sum(1))
        return torch.cat(scores).cpu().numpy() - 0.5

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
            self.encoder = SentenceTransformer(
                self.config["encoder"], device=pick_device()
            )
            self.encoder.max_seq_length = self.config["max_seq_length"]
        emb = self.encoder.encode(
            list(texts),
            batch_size=self.config["batch_size"],
            normalize_embeddings=True,
        )
        return np.asarray(emb, dtype=np.float32)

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
    model.encoder.save(str(directory / ENCODER_DIR))
    encoder, model.encoder = model.encoder, None
    with (directory / HEADS_FILE).open("wb") as file:
        pickle.dump(model, file)
    model.encoder = encoder


def load(config, directory):
    # Only ever load a file that save() wrote: unpickling can run any code.
    with (directory / HEADS_FILE).open("rb") as file:
        model = pickle.load(file)
    model.encoder = SentenceTransformer(
        str(directory / ENCODER_DIR), device=pick_device()
    )
    model.encoder.max_seq_length = model.config["max_seq_length"]
    if torch.cuda.is_available():
        model.encoder.half()  # inference only: faster on the L4's tensor cores
    return model
