"""tfidf_static_emb with a leaner inference: same models, less time.

- The potion-multilingual-128M table is saved as a float16 .npy file and
  memory-mapped, so only the rows of the tokens in the test prompts are read
  (about 50,000 of 500,000). Embeddings are a numpy mean over token ids, which
  matches model2vec's output (cosine 0.99999) without importing it.
- TF-IDF runs in a thread while the embeddings, the logistic regression and the
  kNN run, and the kNN is split across CPU cores.

Training still uses model2vec, only to fetch the table and the tokenizer.
"""

import os
import pickle
import shutil
from concurrent.futures import ProcessPoolExecutor
from itertools import chain
from multiprocessing import get_all_start_methods, get_context
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_union
from sklearn.svm import LinearSVC

CONFIG = {
    "name": "tfidf_static_fast",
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
TABLE_FILE = "embeddings_f16.npy"
TOKENIZER_FILE = "tokenizer.json"
UNK_FILE = "unk_id.txt"

_EXPORTED: dict[str, Path] = {}  # one export per process, reused across cv folds


def export_encoder(name, directory):
    """Write the float16 table, tokenizer and unknown-token id (training only)."""
    from model2vec import StaticModel

    model = StaticModel.from_pretrained(name, force_download=False)
    np.save(directory / TABLE_FILE, np.asarray(model.embedding, dtype=np.float16))
    model.tokenizer.save(str(directory / TOKENIZER_FILE))
    unk = model.unk_token_id
    (directory / UNK_FILE).write_text("" if unk is None else str(unk))


class LeanEncoder:
    """Mean of the token vectors, L2-normalized, as model2vec computes it."""

    def __init__(self, directory, max_length):
        from tokenizers import Tokenizer

        self.directory = Path(directory)
        self.max_length = max_length
        self.tokenizer = Tokenizer.from_file(str(self.directory / TOKENIZER_FILE))
        self.tokenizer.no_padding()
        self.tokenizer.no_truncation()
        unk = (self.directory / UNK_FILE).read_text().strip()
        self.unk_id = int(unk) if unk else None
        self.table = np.load(self.directory / TABLE_FILE, mmap_mode="r")

    def encode(self, texts):
        batch = self.tokenizer.encode_batch_fast(list(texts), add_special_tokens=False)
        rows = [e.ids for e in batch]
        n = len(rows)
        raw_len = np.fromiter(map(len, rows), dtype=np.int64, count=n)
        flat = np.fromiter(chain.from_iterable(rows), dtype=np.int64, count=int(raw_len.sum()))
        sentence = np.repeat(np.arange(n), raw_len)
        # Drop unknown tokens, then keep the first max_length tokens of each prompt.
        keep = flat != self.unk_id if self.unk_id is not None else np.ones(len(flat), bool)
        rank = np.cumsum(keep) - 1  # rank among kept tokens, over all prompts
        kept_before = np.concatenate([[0], np.cumsum(np.bincount(sentence[keep], minlength=n))])
        keep &= (rank - kept_before[sentence]) < self.max_length
        flat, sentence = flat[keep], sentence[keep]
        lengths = np.bincount(sentence, minlength=n)

        # Read each distinct token's row once (a few % of the table), then sum
        # the rows of each prompt with a sparse count matrix.
        unique, column = np.unique(flat, return_inverse=True)
        counts = csr_matrix(
            (np.ones(len(flat), dtype=np.float32), (sentence, column)), shape=(n, len(unique))
        )
        out = np.asarray(counts @ np.asarray(self.table[unique], dtype=np.float32))
        out /= np.maximum(lengths, 1)[:, None]
        return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)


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

    def svc_scores(self, texts):
        return self.svc.decision_function(self.vec.transform(texts))

    def knn(self, emb):
        index = self.index.astype(np.float32).T
        scores = []
        for start in range(0, len(emb), 1024):  # bounds memory
            sims = emb[start : start + 1024] @ index
            top = np.argpartition(-sims, self.k, axis=1)[:, : self.k]
            w = np.clip(np.take_along_axis(sims, top, axis=1), 0, None) + 1e-8
            scores.append((self.index_y[top] * w).sum(1) / w.sum(1))
        return np.concatenate(scores) - 0.5

    def scores(self, texts, emb_fn):
        """One column per base model, positive means unsafe.

        TF-IDF and the kNN are split into chunks run by forked worker
        processes, which inherit the fitted models without copying them.
        Without fork (Windows), everything runs in this process.
        """
        workers = _workers(len(texts))
        if workers == 1:
            emb = emb_fn(texts)
            return np.column_stack(
                [self.svc_scores(texts), self.emb_lr.decision_function(emb), self.knn(emb)]
            )
        global _SHARED
        _SHARED = self
        try:
            with ProcessPoolExecutor(workers, mp_context=get_context("fork")) as pool:
                bounds = np.linspace(0, len(texts), workers + 1, dtype=int)
                pieces = list(zip(bounds[:-1], bounds[1:], strict=True))
                svc = [pool.submit(_svc_chunk, texts[a:b]) for a, b in pieces]
                emb = emb_fn(texts)
                knn = [pool.submit(_knn_chunk, emb[a:b]) for a, b in pieces]
                return np.column_stack(
                    [
                        np.concatenate([f.result() for f in svc]),
                        self.emb_lr.decision_function(emb),
                        np.concatenate([f.result() for f in knn]),
                    ]
                )
        finally:
            _SHARED = None


_SHARED: "BaseModels | None" = None  # read by forked workers
MIN_ROWS_PER_WORKER = 500  # below this, starting processes costs more than it saves


def _workers(rows):
    if "fork" not in get_all_start_methods():
        return 1
    return max(1, min(os.cpu_count() or 1, rows // MIN_ROWS_PER_WORKER))


def _svc_chunk(texts):
    assert _SHARED is not None
    return _SHARED.svc_scores(texts)


def _knn_chunk(emb):
    assert _SHARED is not None
    return _SHARED.knn(emb)


class Ensemble:
    def __init__(self, config, encoder=None):
        self.config = config
        self.encoder = encoder

    def _encoder(self):
        if self.encoder is None:
            import tempfile

            name = self.config["encoder"]
            if name not in _EXPORTED:
                directory = Path(tempfile.mkdtemp(prefix="static_encoder_"))
                export_encoder(name, directory)
                _EXPORTED[name] = directory
            self.encoder = LeanEncoder(_EXPORTED[name], self.config["max_length"])
        return self.encoder

    def fit(self, texts, labels):
        c = self.config
        texts, y = list(texts), np.asarray(labels)
        emb = self._encoder().encode(texts)
        oof = np.zeros((len(texts), 3))
        folds = StratifiedKFold(c["stack_folds"], shuffle=True, random_state=c["seed"])
        for a, b in folds.split(texts, y):
            part = BaseModels(c, [texts[i] for i in a], emb[a], y[a])
            held_out = [texts[i] for i in b]  # already embedded: reuse emb[b]
            oof[b] = part.scores(held_out, lambda _texts, rows=b: emb[rows])
        self.meta = LogisticRegression().fit(oof, y)
        self.base = BaseModels(c, texts, emb, y)
        return self

    def predict(self, texts):
        texts = list(texts)
        return self.meta.predict(self.base.scores(texts, self._encoder().encode))

    def predict_proba(self, texts):
        """Probability that each prompt is unsafe (used by the cascade recipe)."""
        texts = list(texts)
        return self.meta.predict_proba(self.base.scores(texts, self._encoder().encode))[:, 1]


def build(config):
    return Ensemble(config)


def save(model, directory):
    target = directory / ENCODER_DIR
    target.mkdir(parents=True, exist_ok=True)
    for name in (TABLE_FILE, TOKENIZER_FILE, UNK_FILE):
        shutil.copy(model.encoder.directory / name, target / name)
    encoder, model.encoder = model.encoder, None
    with (directory / HEADS_FILE).open("wb") as file:
        pickle.dump(model, file)
    model.encoder = encoder


def load(config, directory):
    # Only ever load a file that save() wrote: unpickling can run any code.
    with (directory / HEADS_FILE).open("rb") as file:
        model = pickle.load(file)
    model.encoder = LeanEncoder(directory / ENCODER_DIR, model.config["max_length"])
    return model
