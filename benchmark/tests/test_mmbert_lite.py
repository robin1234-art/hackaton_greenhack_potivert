"""mmbert_lite must compute what transformers computes, from the same weights.

Skipped when the model folder is not downloaded (weights are not in Git).
"""

import csv
from pathlib import Path

import pytest

from benchmark.recipes import mmbert_finetuned, mmbert_lite

DIRECTORY = mmbert_lite.MODELS / mmbert_lite.CONFIG["name"]
SAMPLE = Path(__file__).resolve().parents[2] / "data" / "sample.csv"

pytestmark = pytest.mark.skipif(
    not (DIRECTORY / "model.safetensors").is_file(),
    reason=f"{DIRECTORY} not downloaded",
)


@pytest.fixture(scope="module")
def models():
    config = {**mmbert_lite.CONFIG, "device": "cpu"}
    reference = mmbert_finetuned.MmbertClassifier(
        {**mmbert_finetuned.CONFIG, **config}, DIRECTORY
    )
    return mmbert_lite.ModernBertLite(config, DIRECTORY), reference


def texts():
    with SAMPLE.open(newline="", encoding="utf-8") as file:
        rows = [row["text"] for row in csv.DictReader(file)]
    # A long text too, to cover truncation and the sliding-window layers.
    return rows + [" ".join(rows) * 10]


def test_same_token_ids(models):
    lite, reference = models
    expected = reference.tokenizer(texts(), truncation=True, max_length=512)
    assert lite.token_ids(texts()) == expected["input_ids"]


def test_same_logits(models):
    import torch

    lite, reference = models
    batch = reference.tokenizer(
        texts(), truncation=True, max_length=512, padding=True, return_tensors="pt"
    )
    with torch.inference_mode():
        expected = reference.model(**batch).logits
        logits = lite.logits(batch["input_ids"], batch["attention_mask"].bool())
    torch.testing.assert_close(logits, expected, atol=1e-3, rtol=1e-3)


def test_same_predictions(models):
    lite, reference = models
    assert lite.predict(texts()) == reference.predict(texts())
