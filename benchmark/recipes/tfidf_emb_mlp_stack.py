"""Stack word + character TF-IDF with an MLP and a kNN on sentence embeddings.

Same idea as tfidf_emb_ensemble (feat/ensemble), with an MLP in place of the
logistic regression on the embedding. Three base models score each prompt:

- svc: LinearSVC on word 1-2 and char_wb 2-5 TF-IDF;
- mlp: one hidden layer of 256 units on the frozen MiniLM embedding;
- knn: similarity-weighted share of unsafe prompts among the k nearest
  training prompts.

A logistic regression combines the three scores. It is fitted on out-of-fold
scores of the training set, so it learns how far to trust each model on
prompts it has not seen. Exploration: notebooks/explore_mlp.py.
"""

import hashlib
import pickle

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_union
from sklearn.svm import LinearSVC

CONFIG = {
    "name": "tfidf_emb_mlp_stack",
    "encoder": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    "max_seq_length": 256,
    "batch_size": 64,
    "svc_C": 0.5,
    "mlp_hidden": [256],
    "mlp_alpha": 1e-3,
    "k": 15,
    "stack_folds": 3,
    "seed": 0,
}

ENCODER_DIR = "encoder"
HEADS_FILE = "heads.pkl"

# Training embeddings by prompt, shared by the cv folds: the encoder is frozen, so a
# prompt's embedding never depends on the fold. predict() never reads it, so
# recorded prediction times stay honest.
_TRAINING_CACHE: dict[str, np.ndarray] = {}


def pick_device():
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_encoder(name_or_path, config):
    # Imported here: only this recipe pays for loading torch.
    from sentence_transformers import SentenceTransformer

    encoder = SentenceTransformer(str(name_or_path), device=pick_device())
    encoder.max_seq_length = config["max_seq_length"]
    return encoder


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
        self.mlp = MLPClassifier(
            hidden_layer_sizes=tuple(config["mlp_hidden"]),
            alpha=config["mlp_alpha"],
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=5,
            max_iter=200,
            random_state=config["seed"],
        ).fit(emb, y)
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
        p = np.clip(self.mlp.predict_proba(emb)[:, 1], 1e-6, 1 - 1e-6)
        return np.column_stack(
            [
                self.svc.decision_function(self.vec.transform(texts)),
                np.log(p / (1 - p)),
                self.knn(emb),
            ]
        )


class Stack:
    def __init__(self, config, encoder=None):
        self.config = config
        self.encoder = encoder

    def embed(self, texts):
        if self.encoder is None:
            self.encoder = load_encoder(self.config["encoder"], self.config)
        return self.encoder.encode(
            list(texts),
            batch_size=self.config["batch_size"],
            normalize_embeddings=True,
        ).astype(np.float32)

    def embed_training(self, texts):
        prefix = self.config["encoder"] + "\0"
        keys = [hashlib.sha256((prefix + t).encode()).hexdigest() for t in texts]
        missing = sorted(
            {
                k: t
                for k, t in zip(keys, texts, strict=True)
                if k not in _TRAINING_CACHE
            }.items()
        )
        if missing:
            vectors = self.embed([t for _, t in missing])
            for (k, _), v in zip(missing, vectors, strict=True):
                _TRAINING_CACHE[k] = v
        return np.stack([_TRAINING_CACHE[k] for k in keys])

    def fit(self, texts, labels):
        c = self.config
        texts, y = list(texts), np.asarray(labels)
        emb = self.embed_training(texts)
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
    return Stack(config)


def save(model, directory):
    if model.encoder is None:  # fit() found every embedding in the cache
        model.encoder = load_encoder(model.config["encoder"], model.config)
    model.encoder.save(str(directory / ENCODER_DIR))
    encoder, model.encoder = model.encoder, None
    with (directory / HEADS_FILE).open("wb") as file:
        pickle.dump(model, file)
    model.encoder = encoder


def load(config, directory):
    # Only ever load a file that save() wrote: unpickling can run any code.
    with (directory / HEADS_FILE).open("rb") as file:
        model = pickle.load(file)
    model.encoder = load_encoder(directory / ENCODER_DIR, model.config)
    return model
