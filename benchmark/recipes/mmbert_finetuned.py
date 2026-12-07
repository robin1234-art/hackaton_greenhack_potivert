"""mmBERT-base fine-tuned in notebooks/mmbert_finetune.ipynb: loads the weights.

The weights live in models/mmbert-safety/ (never the Hub). They were trained on
the CV folds, so only the holdout scores them fairly:

    uv run --group bench python -m benchmark.run holdout \
        benchmark/recipes/mmbert_finetuned.py

`cv` is refused (its test folds were seen in training) and so is `train`: the
notebook trains, this recipe only runs inference.
Device: CUDA (fp16), else MPS, else CPU, unless CONFIG["device"] names one.
"""

from pathlib import Path

CONFIG = {
    "name": "multilingual-e5-small-safety-final",  # folder in models/ that my_eval.py loads
    "device": None,
    # Padded tokens per forward pass: bounds GPU memory whatever the text lengths.
    "token_budget": 32768,
    # Tokens kept per prompt (its start); None keeps up to the model's 8192.
    # Holdout: 512 costs 1 error in 2501 and ~37% of the predict time (on MPS).
    "max_length": 512,
}

MODELS = Path(__file__).resolve().parents[2] / "models"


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


class MmbertClassifier:
    def __init__(self, config, directory):
        weights = Path(directory) / "model.safetensors"
        if not weights.is_file():
            raise SystemExit(f"{weights} not found: download mmbert-safety first")
        # Imported here: importing torch costs measurable energy and time.
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        if config["device"]:
            self.device = torch.device(config["device"])
        elif torch.cuda.is_available():
            self.device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            self.device = torch.device("mps")
        else:
            self.device = torch.device("cpu")
        # fp16 on the GPU (half the memory traffic); fp32 elsewhere, where fp16 is slow.
        dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.budget = config["token_budget"]
        self.max_length = config.get("max_length")
        self.tokenizer = AutoTokenizer.from_pretrained(directory)
        model = AutoModelForSequenceClassification.from_pretrained(
            directory, dtype=dtype
        )
        self.model = model.to(self.device).eval()
        print(f"mmbert-safety on {self.device} ({dtype})", flush=True)

    def fit(self, texts, labels):
        # Holdout passes the whole CV part as training rows; a CV fold passes
        # only 4/5 of it, whose test rows the weights have already seen.
        from benchmark.data import load_rows

        if len(texts) != len(load_rows()[0]):
            raise SystemExit(
                "mmbert_finetuned was trained on the CV folds: holdout only"
            )
        return self

    def predict(self, texts):
        import torch

        max_length = self.max_length or self.tokenizer.model_max_length
        ids = self.tokenizer(list(texts), truncation=True, max_length=max_length)[
            "input_ids"
        ]
        predictions = [0] * len(ids)
        with torch.inference_mode():
            for idx in micro_batches(ids, self.budget):
                batch = self.tokenizer.pad(
                    {"input_ids": [ids[i] for i in idx]}, return_tensors="pt"
                ).to(self.device)
                labels = self.model(**batch).logits.argmax(-1).tolist()
                for i, label in zip(idx, labels, strict=True):
                    predictions[i] = label
        return predictions


def build(config):
    return MmbertClassifier(config, MODELS / config["name"])


def save(model, directory):
    raise SystemExit("Train mmBERT in notebooks/mmbert_finetune.ipynb, not here")


def load(config, directory):
    return MmbertClassifier(config, directory)
