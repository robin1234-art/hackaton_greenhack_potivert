"""tfidf_emb_ensemble with a lighter encoder at inference time.

Same stacking (TF-IDF SVC, logistic regression and kNN on MiniLM embeddings,
logistic regression on top), but MiniLM is exported to ONNX and its weights
quantized to int8. Inference then needs only onnxruntime, tokenizers and numpy:
no torch import, no GPU, and prompts are cut at 128 tokens instead of 256.

The export runs in fit() and needs torch, sentence-transformers and onnx, which
are only used for training.
"""

import pickle
import shutil
import tempfile
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_union
from sklearn.svm import LinearSVC

CONFIG = {
    "name": "tfidf_emb_onnx",
    "encoder": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    "max_seq_length": 128,
    "batch_size": 64,
    "svc_C": 0.5,
    "emb_C": 10.0,
    "k": 15,
    "stack_folds": 3,
    "seed": 0,
}

ENCODER_DIR = "encoder"
HEADS_FILE = "heads.pkl"
ONNX_FILE = "model_int8.onnx"
TOKENIZER_FILE = "tokenizer.json"

_EXPORTED: dict[str, Path] = {}  # one export per process, reused across cv folds


def export_encoder(name, directory):
    """Write MiniLM as int8 ONNX plus its tokenizer to directory (training only)."""
    import torch
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from sentence_transformers import SentenceTransformer

    st = SentenceTransformer(name, device="cpu")
    st.tokenizer.save_pretrained(str(directory))

    class LastHiddenState(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(self, input_ids, attention_mask):
            out = self.model(input_ids=input_ids, attention_mask=attention_mask)
            return out.last_hidden_state

    dummy = st.tokenizer(["a", "a longer example"], padding=True, return_tensors="pt")
    fp32 = directory / "model_fp32.onnx"
    torch.onnx.export(
        LastHiddenState(st[0].auto_model.eval()),
        (dummy["input_ids"], dummy["attention_mask"]),
        str(fp32),
        input_names=["input_ids", "attention_mask"],
        output_names=["last_hidden_state"],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "seq"},
            "attention_mask": {0: "batch", 1: "seq"},
            "last_hidden_state": {0: "batch", 1: "seq"},
        },
        opset_version=17,
        dynamo=False,
    )
    quantize_dynamic(str(fp32), str(directory / ONNX_FILE), weight_type=QuantType.QInt8)
    fp32.unlink()


class OnnxEncoder:
    """Mean-pooled, L2-normalized MiniLM embeddings from the int8 ONNX model."""

    def __init__(self, directory, max_length, batch_size):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.directory = Path(directory)
        self.batch_size = batch_size
        self.tokenizer = Tokenizer.from_file(str(self.directory / TOKENIZER_FILE))
        self.tokenizer.enable_truncation(max_length)
        pad_id = self.tokenizer.token_to_id("<pad>")
        self.tokenizer.enable_padding(pad_id=pad_id, pad_token="<pad>")
        self.session = ort.InferenceSession(
            str(self.directory / ONNX_FILE), providers=["CPUExecutionProvider"]
        )

    def encode(self, texts):
        texts = list(texts)
        result = np.zeros((len(texts), 384), dtype=np.float32)
        order = np.argsort([len(t) for t in texts])  # similar lengths: less padding
        for start in range(0, len(texts), self.batch_size):
            idx = order[start : start + self.batch_size]
            batch = self.tokenizer.encode_batch([texts[i] for i in idx])
            ids = np.array([e.ids for e in batch], dtype=np.int64)
            mask = np.array([e.attention_mask for e in batch], dtype=np.int64)
            hidden = self.session.run(None, {"input_ids": ids, "attention_mask": mask})[0]
            weights = mask[..., None].astype(np.float32)
            emb = (hidden * weights).sum(1) / np.maximum(weights.sum(1), 1e-9)
            result[idx] = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12)
        return result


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

    def _encoder(self):
        if self.encoder is None:
            name = self.config["encoder"]
            if name not in _EXPORTED:
                directory = Path(tempfile.mkdtemp(prefix="onnx_encoder_"))
                export_encoder(name, directory)
                _EXPORTED[name] = directory
            self.encoder = OnnxEncoder(
                _EXPORTED[name], self.config["max_seq_length"], self.config["batch_size"]
            )
        return self.encoder

    def fit(self, texts, labels):
        c = self.config
        texts, y = list(texts), np.asarray(labels)
        emb = self._encoder().encode(texts)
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
        return self.meta.predict(self.base.scores(texts, self._encoder().encode(texts)))

    def predict_proba(self, texts):
        """Probability that each prompt is unsafe (used by the cascade recipe)."""
        texts = list(texts)
        scores = self.base.scores(texts, self._encoder().encode(texts))
        return self.meta.predict_proba(scores)[:, 1]


def build(config):
    return Ensemble(config)


def save(model, directory):
    target = directory / ENCODER_DIR
    target.mkdir(parents=True, exist_ok=True)
    for name in (ONNX_FILE, TOKENIZER_FILE):
        shutil.copy(model.encoder.directory / name, target / name)
    encoder, model.encoder = model.encoder, None
    with (directory / HEADS_FILE).open("wb") as file:
        pickle.dump(model, file)
    model.encoder = encoder


def load(config, directory):
    # Only ever load a file that save() wrote: unpickling can run any code.
    with (directory / HEADS_FILE).open("rb") as file:
        model = pickle.load(file)
    c = model.config
    model.encoder = OnnxEncoder(
        directory / ENCODER_DIR, c["max_seq_length"], c["batch_size"]
    )
    return model
