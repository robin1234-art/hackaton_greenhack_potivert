"""Each lite recipe must compute what transformers computes, from the same weights.

A recipe is skipped when its model folder is not downloaded (weights are not
in Git).
"""

import csv
from pathlib import Path

import pytest

from benchmark.recipes import bert_lite, mmbert_finetuned, mmbert_lite

SAMPLE = Path(__file__).resolve().parents[2] / "data" / "sample.csv"
RECIPES = [mmbert_lite, bert_lite]


@pytest.fixture(scope="module", params=RECIPES, ids=lambda r: r.__name__)
def models(request):
    recipe = request.param
    directory = recipe.MODELS / recipe.CONFIG["name"]
    if not (directory / "model.safetensors").is_file():
        pytest.skip(f"{directory} not downloaded")
    config = {**recipe.CONFIG, "device": "cpu"}
    reference = mmbert_finetuned.MmbertClassifier(
        {**mmbert_finetuned.CONFIG, **config}, directory
    )
    return recipe.load(config, directory), reference


def texts():
    with SAMPLE.open(newline="", encoding="utf-8") as file:
        rows = [row["text"] for row in csv.DictReader(file)]
    # A long text too, to cover truncation and ModernBERT's sliding window.
    return rows + [" ".join(rows) * 10]


def test_same_token_ids(models):
    lite, reference = models
    expected = reference.tokenizer(texts(), truncation=True, max_length=512)
    assert lite.token_ids(texts()) == expected["input_ids"]


def test_same_padding_token(models):
    lite, reference = models
    assert lite.pad_id == reference.tokenizer.pad_token_id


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
