"""Fine-tune a pretrained encoder end to end: safe (0) or unsafe (1).

Used by the recipes benchmark/recipes/ft_*.py. The config holds the model
(model_name, revision, trust_remote_code) and the training settings.

Inference is what the challenge measures, so it runs in half precision on a GPU,
with prompts sorted by length to pad as little as possible.
"""

from __future__ import annotations

import gc
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
from torch.nn.functional import cross_entropy
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

PREDICT_BATCH_SIZE = 64


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def pad(sequences: list[list[int]], value: int, device: str) -> torch.Tensor:
    """Right-pad to the longest sequence of the batch, not to max_length."""
    return torch.nn.utils.rnn.pad_sequence(
        [torch.tensor(s) for s in sequences], batch_first=True, padding_value=value
    ).to(device)


def training_batches(
    lengths: Sequence[int], batch_size: int, generator: torch.Generator
) -> list[list[int]]:
    """Shuffled batches of rows of similar length."""
    order = torch.randperm(len(lengths), generator=generator).tolist()
    batches: list[list[int]] = []
    for start in range(0, len(order), 50 * batch_size):  # sort inside large chunks
        chunk = sorted(order[start : start + 50 * batch_size], key=lengths.__getitem__)
        batches += [chunk[i : i + batch_size] for i in range(0, len(chunk), batch_size)]
    order = torch.randperm(len(batches), generator=generator).tolist()
    return [batches[i] for i in order]


def default_rope(config, device=None, seq_len=None, **kwargs):
    """Rotary frequencies that EuroBERT's code expects from transformers 4."""
    exponent = torch.arange(0, config.head_dim, 2, device=device).float()
    theta = config.rope_parameters["rope_theta"]
    return 1.0 / theta ** (exponent / config.head_dim), 1.0


def restore_rotary_frequencies(model: torch.nn.Module) -> None:
    """Recompute EuroBERT's position frequencies after loading it.

    They are not saved with the weights, and transformers 5 leaves them at zero:
    the model would run without word order, and without any error.
    """
    for module in model.modules():
        if getattr(module, "rope_init_fn", None) is default_rope:
            rotary: Any = module
            frequencies, _ = default_rope(rotary.config, rotary.inv_freq.device)
            rotary.inv_freq = rotary.original_inv_freq = frequencies


class FineTunedClassifier:
    def __init__(self, config: dict):
        self.config = config
        self.device = pick_device()
        self.model: Any = None
        self.tokenizer: Any = None

    def _load(self, source: str, **kwargs) -> None:
        remote = self.config.get("trust_remote_code", False)
        if remote:
            ROPE_INIT_FUNCTIONS.setdefault("default", default_rope)
        self.tokenizer = AutoTokenizer.from_pretrained(source, **kwargs)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            source, num_labels=2, trust_remote_code=remote, **kwargs
        )
        restore_rotary_frequencies(self.model)

    def _encode(self, texts: Sequence[str]) -> list[list[int]]:
        return self.tokenizer(
            list(texts), truncation=True, max_length=self.config["max_length"]
        )["input_ids"]

    def _forward(self, sequences: list[list[int]]) -> torch.Tensor:
        input_ids = pad(sequences, self.tokenizer.pad_token_id, self.device)
        mask = pad([[1] * len(s) for s in sequences], 0, self.device)
        return self.model(input_ids=input_ids, attention_mask=mask).logits

    # --- Training -----------------------------------------------------------
    def fit(self, texts: Sequence[str], labels: Sequence[int]) -> FineTunedClassifier:
        config = self.config
        gc.collect()  # free the previous fold's model before loading a new one
        if self.device == "mps":
            torch.mps.empty_cache()
        torch.manual_seed(config["seed"])  # head initialisation and dropout
        self._load(config["model_name"], revision=config["revision"])
        self.model.float().to(self.device).train()

        sequences = self._encode(texts)
        lengths = [len(s) for s in sequences]
        targets = torch.tensor([int(label) for label in labels])
        generator = torch.Generator().manual_seed(config["seed"])
        epochs = [
            training_batches(lengths, config["batch_size"], generator)
            for _ in range(config["epochs"])
        ]

        # No weight decay on biases and normalisation weights.
        parameters = list(self.model.parameters())
        optimizer = torch.optim.AdamW(
            [
                {"params": [p for p in parameters if p.ndim > 1], "weight_decay": 0.01},
                {"params": [p for p in parameters if p.ndim <= 1], "weight_decay": 0.0},
            ],
            lr=config["lr"],
        )
        steps = sum(len(batches) for batches in epochs)
        warmup = max(1, steps // 10)
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lambda step: min(
                (step + 1) / warmup, (steps - step) / max(1, steps - warmup)
            ),
        )
        # Native bfloat16 only: on a T4 it is emulated.
        mixed = self.device == "cuda" and torch.cuda.is_bf16_supported(
            including_emulation=False
        )

        for epoch, batches in enumerate(epochs):
            total = torch.zeros((), device=self.device)
            for batch in batches:
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=mixed):
                    logits = self._forward([sequences[i] for i in batch])
                    loss = cross_entropy(logits, targets[batch].to(self.device))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(parameters, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                total += loss.detach()
            print(
                f"  epoch {epoch + 1}/{len(epochs)}: "
                f"loss {total.item() / len(batches):.4f}",
                flush=True,
            )
        return self

    # --- Inference ----------------------------------------------------------
    def _for_inference(self) -> None:
        self.model.eval()
        if self.device == "cpu":
            self.model.float()  # half precision is slow or missing on CPU
        else:
            self.model.half()
        self.model.to(self.device)
        restore_rotary_frequencies(self.model)  # half() rounded them

    def predict(self, texts: Sequence[str]) -> list[int]:
        if self.model is None:
            raise RuntimeError("call fit() or load() before predict()")
        if not texts:
            return []
        self._for_inference()
        sequences = self._encode(texts)
        order = sorted(range(len(sequences)), key=lambda i: len(sequences[i]))
        predictions = [0] * len(sequences)
        with torch.inference_mode():
            for start in range(0, len(order), PREDICT_BATCH_SIZE):
                batch = order[start : start + PREDICT_BATCH_SIZE]
                logits = self._forward([sequences[i] for i in batch])
                unsafe = (logits[:, 1] > logits[:, 0]).int().tolist()
                for index, label in zip(batch, unsafe, strict=True):
                    predictions[index] = label
        return predictions

    # --- Persistence --------------------------------------------------------
    def save(self, directory: Path) -> None:
        """Write everything needed offline, in half precision to load less."""
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("call fit() before save()")
        self.model.half().save_pretrained(directory)
        self.tokenizer.save_pretrained(directory)

    @classmethod
    def load(cls, config: dict, directory: Path) -> FineTunedClassifier:
        classifier = cls(config)
        classifier._load(str(directory), local_files_only=True)
        classifier._for_inference()
        return classifier
