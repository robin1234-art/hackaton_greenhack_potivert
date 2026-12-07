"""Transfer learning: fine-tune xlm-roberta-base, a general-purpose multilingual
encoder never fine-tuned on a safety/guardrail/moderation task.
"""

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

CONFIG = {
    "name": "xlmr_base",
    "model_name": "xlm-roberta-base",
    "max_length": 256,  # ~p95 of prompt length (198 words); longer prompts are truncated
    "epochs": 3,
    "batch_size": 16,
    "learning_rate": 2e-5,
    "seed": 42,
}


def device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class EncodedDataset(Dataset):
    def __init__(self, encodings, labels=None):
        self.encodings = encodings
        self.labels = labels

    def __len__(self):
        return len(self.encodings["input_ids"])

    def __getitem__(self, idx):
        item = {key: value[idx] for key, value in self.encodings.items()}
        if self.labels is not None:
            item["labels"] = torch.tensor(self.labels[idx])
        return item


class XLMRClassifier:
    def __init__(self, config):
        self.config = config
        torch.manual_seed(config["seed"])
        self.device = device()
        self.tokenizer = AutoTokenizer.from_pretrained(config["model_name"])
        self.model = AutoModelForSequenceClassification.from_pretrained(
            config["model_name"], num_labels=2
        ).to(self.device)

    def _encode(self, texts):
        return self.tokenizer(
            texts,
            truncation=True,
            padding=True,
            max_length=self.config["max_length"],
            return_tensors="pt",
        )

    def fit(self, texts, labels):
        dataset = EncodedDataset(self._encode(texts), labels)
        loader = DataLoader(dataset, batch_size=self.config["batch_size"], shuffle=True)
        optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=self.config["learning_rate"]
        )
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=0,
            num_training_steps=len(loader) * self.config["epochs"],
        )

        self.model.train()
        for _ in range(self.config["epochs"]):
            for batch in loader:
                batch = {key: value.to(self.device) for key, value in batch.items()}
                optimizer.zero_grad()
                self.model(**batch).loss.backward()
                optimizer.step()
                scheduler.step()

    def predict(self, texts):
        self.model.eval()
        predictions = []
        batch_size = self.config["batch_size"]
        with torch.no_grad():
            for start in range(0, len(texts), batch_size):
                encodings = self._encode(texts[start : start + batch_size]).to(
                    self.device
                )
                logits = self.model(**encodings).logits
                predictions.extend(logits.argmax(dim=-1).cpu().tolist())
        return predictions


def build(config):
    return XLMRClassifier(config)
