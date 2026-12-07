"""mmBERT-small distilled from the mmBERT teacher, fine-tuned end to end.

Trained on a Kaggle GPU (notebooks/kaggle_distill.ipynb), not by benchmark.run:
unzip the exported archive at the repository root, which creates
models/mmbert_small_kd_<MAX_LENGTH>/. Fold 0: 0.906 at 256 tokens.
"""

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MAX_LENGTH = 128  # 128 or 256: which exported model to load
CONFIG = {
    "name": f"mmbert_small_kd_{MAX_LENGTH}",
    "max_length": MAX_LENGTH,
    "batch_size": 128,
}


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class Classifier:
    def __init__(self, config, directory):
        self.config = config
        self.device = pick_device()
        self.tokenizer = AutoTokenizer.from_pretrained(directory)
        # Half precision on the L4: faster and less energy; CPU stays in fp32.
        dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.model = AutoModelForSequenceClassification.from_pretrained(
            directory, dtype=dtype
        ).to(self.device)
        self.model.eval()

    def fit(self, texts, labels):
        raise SystemExit(
            "Trained on Kaggle: run notebooks/kaggle_distill.ipynb, then unzip "
            "its archive at the repository root"
        )

    def predict(self, texts):
        enc = self.tokenizer(
            list(texts), truncation=True, max_length=self.config["max_length"]
        )
        features = [{k: enc[k][i] for k in enc} for i in range(len(texts))]
        # Sorted by length so each batch pads as little as possible.
        order = np.argsort([len(f["input_ids"]) for f in features], kind="stable")
        labels = np.zeros(len(texts), dtype=np.int64)
        size = self.config["batch_size"]
        with torch.inference_mode():
            for start in range(0, len(order), size):
                idx = order[start : start + size]
                batch = self.tokenizer.pad(
                    [features[i] for i in idx], return_tensors="pt"
                ).to(self.device)
                logits = self.model(**batch).logits
                labels[idx] = logits.argmax(-1).cpu().numpy()
        return labels.tolist()


def build(config):
    return Classifier.__new__(Classifier)  # fit() explains where training happens


def save(model, directory):
    raise SystemExit("The model is saved by the Kaggle notebook")


def load(config, directory):
    return Classifier(config, directory)
