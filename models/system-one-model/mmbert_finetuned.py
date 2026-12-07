"""mmBERT fine-tuned in notebooks/mmbert_finetune.ipynb: loads the weights, no training.

The weights come from models/mmbert-safety/ only (never the Hub). They were
trained on the CV folds, so the only fair test is the holdout:

    python -m benchmark.run holdout models/system-one-model/mmbert_finetuned.py

`cv` is refused: its test folds are rows the model has already been trained on.
Device: CUDA (fp16), else MPS, else CPU, unless CONFIG["device"] names one.
"""

import functools
import hashlib
import json
from pathlib import Path

MODEL_DIR = Path(__file__).resolve().parents[1] / "mmbert-safety"
WEIGHTS = MODEL_DIR / "model.safetensors"


def _weights_sha256():
    if not WEIGHTS.is_file():
        return None
    return hashlib.sha256(WEIGHTS.read_bytes()).hexdigest()


CONFIG = {
    "name": "mmbert_finetuned",
    "device": None,
    # Padded tokens per forward pass: same rule as predict_proba in the notebook.
    "token_budget": 32768,
    # Which weights produced the score: results stay traceable across runs.
    "weights_sha256": _weights_sha256(),
}


@functools.cache
def load_model(device_name):
    if not WEIGHTS.is_file():
        raise SystemExit(f"{WEIGHTS} not found: unzip mmbert-safety.zip there first")
    import torch  # imported here so that other recipes don't need torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    if device_name:
        device = torch.device(device_name)
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    # fp16 on the GPU, as at evaluation time; fp32 elsewhere (fp16 is slow on CPU).
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR, dtype=dtype)
    return tokenizer, model.to(device).eval(), device


def micro_batches(ids, budget):
    """Group sequences, shortest first, so each padded group fits in `budget` tokens."""
    order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
    chunk: list[int] = []
    for i in order:
        if chunk and (len(chunk) + 1) * len(ids[i]) > budget:
            yield chunk
            chunk = []
        chunk.append(i)
    if chunk:
        yield chunk


class MmbertFinetuned:
    def __init__(self, config):
        self.config = config
        self.tokenizer, self.model, self.device = load_model(config["device"])

    def fit(self, texts, labels):
        # Holdout mode passes the whole CV part as training rows; a CV fold
        # passes only 4/5 of it. Anything else would score seen rows.
        from benchmark.data import load_rows

        cv_rows, _ = load_rows()
        if len(texts) != len(cv_rows):
            raise SystemExit(
                "mmbert_finetuned was trained on the CV folds: run it on the "
                "holdout only (python -m benchmark.run holdout ...)"
            )
        metrics = MODEL_DIR / "training_metrics.json"
        if metrics.is_file():
            trained = json.loads(metrics.read_text(encoding="utf-8"))
            print(f"weights validated on: {trained.get('validation')}", flush=True)

    def predict(self, texts):
        import torch

        ids = self.tokenizer(
            list(texts), truncation=True, max_length=self.tokenizer.model_max_length
        )["input_ids"]
        predictions = [0] * len(ids)
        with torch.no_grad():
            for idx in micro_batches(ids, self.config["token_budget"]):
                batch = self.tokenizer.pad(
                    {"input_ids": [ids[i] for i in idx]}, return_tensors="pt"
                ).to(self.device)
                logits = self.model(**batch).logits
                for i, label in zip(idx, logits.argmax(-1).tolist(), strict=True):
                    predictions[i] = label
        return predictions


def build(config):
    return MmbertFinetuned(config)
