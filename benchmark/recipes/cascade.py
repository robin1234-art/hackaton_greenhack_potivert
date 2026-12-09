"""Cascade: a cheap model answers, a costly one decides only the uncertain prompts.

Every prompt goes through the small model. When its probability of "unsafe" is
within `margin` of 0.5, the prompt is sent to the big model, whose answer is
kept. The big model is loaded only if at least one prompt needs it.

Each stage is a recipe of benchmark/recipes/ plus its folder in models/, so
switching models means editing CONFIG only. A stage's model must give
probabilities: a predict_proba(texts) method (tfidf_static_fast,
tfidf_emb_onnx), logits (BERT recipes built on benchmark/lite.py, such as
bert_lite) or a transformers model and tokenizer (mmbert_small_kd).

How to use it:

1. Put each stage's trained weights in models/<folder> (they are not in Git).
   The current placeholders are Martin's v1 submissions; their weights are on
   the team's DVC storage, under the models/*.dvc files of submissions
   0cf791bc (e5-small) and 1f021fd2 (mmbert_small_kd_256).
2. To use other models, such as the ones retrained on v2, edit CONFIG["small"]
   and CONFIG["big"]: the recipe file name and the folder in models/.
3. Tune CONFIG["margin"]: a larger margin sends more prompts to the big model
   (more accuracy, more energy). The cascade prints how many it sent.
4. Check it offline, then submit with my_eval.py (RECIPE = "cascade"):

    HF_HUB_OFFLINE=1 uv run --locked python my_eval.py

Submit both folders, for example:

    uvx greenaihack@latest submit --script my_eval.py \
        --model models/multilingual-e5-small-safety-final \
        --model models/mmbert_small_kd_256 --dataset llm-safety/v2
"""

import copy
import importlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

CONFIG = {
    "name": "cascade",
    # e5-small retrained on v2 (submission 6433c6a8), trained at 256 tokens.
    "small": {
        "recipe": "bert_lite",
        "model": "multilingual-e5-small-safety-v2",
        "config": {"max_length": 256},
    },
    # mmbert_lite runs the same weights as mmbert_small_kd without importing
    # transformers. "config" overrides the recipe's CONFIG: this model was
    # trained and evaluated on prompts cut at 256 tokens.
    "big": {
        "recipe": "mmbert_lite",
        "model": "mmbert_small_kd_256",
        "config": {"max_length": 256},
    },
    # Send a prompt to the big model when |p_small - 0.5| < margin.
    # 0 never calls it; 0.5 sends every prompt.
    "margin": 0.2,
    # Load the big model in parallel with the small one's work (see predict).
    "preload_big": True,
}

MODELS = Path(__file__).resolve().parents[2] / "models"


def _stage(stage):
    """Import a stage's recipe and its config, with the stage's model folder."""
    recipe = importlib.import_module(f"benchmark.recipes.{stage['recipe']}")
    config = copy.deepcopy(recipe.CONFIG)
    config.update(stage.get("config", {}))
    config["name"] = stage["model"]
    return recipe, config


def unsafe_probability(model, texts):
    """P(unsafe) for each text, from predict_proba or from the model's logits."""
    if hasattr(model, "predict_proba"):
        return np.asarray(model.predict_proba(texts), dtype=np.float64)
    if hasattr(model, "logits"):
        return _lite_probability(model, texts)
    if hasattr(model, "model") and hasattr(model, "tokenizer"):
        return _transformers_probability(model, texts)
    raise SystemExit(f"{type(model).__name__} gives no probabilities: no cascade")


def _transformers_probability(model, texts):
    """Same batching as mmbert_small_kd's predict, keeping softmax(logits)[:, 1]."""
    import torch

    config = model.config
    enc = model.tokenizer(list(texts), truncation=True, max_length=config["max_length"])
    features = [{k: enc[k][i] for k in enc} for i in range(len(texts))]
    order = np.argsort([len(f["input_ids"]) for f in features], kind="stable")
    probability = np.zeros(len(texts))
    with torch.inference_mode():
        for start in range(0, len(order), config["batch_size"]):
            idx = order[start : start + config["batch_size"]]
            batch = model.tokenizer.pad([features[i] for i in idx], return_tensors="pt")
            logits = model.model(**batch.to(model.device)).logits
            probability[idx] = torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy()
    return probability


def _lite_probability(model, texts):
    """Same batching as LiteClassifier.predict, keeping softmax(logits)[:, 1]."""
    import torch

    from benchmark.lite import micro_batches  # only on branches with BERT recipes

    ids = model.token_ids(texts)
    probability = np.zeros(len(ids))
    with torch.inference_mode():
        for idx in micro_batches(ids, model.budget):
            width = max(len(ids[i]) for i in idx)
            batch = torch.full((len(idx), width), model.pad_id, dtype=torch.long)
            mask = torch.zeros((len(idx), width), dtype=torch.bool)
            for row, i in enumerate(idx):
                batch[row, : len(ids[i])] = torch.tensor(ids[i])
                mask[row, : len(ids[i])] = True
            logits = model.logits(batch.to(model.device), mask.to(model.device))
            p = torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy()
            probability[idx] = p
    return probability


class Cascade:
    def __init__(self, config, small=None, big=None):
        self.config = config
        self.small = small
        self.big = big  # loaded on first use

    def _load(self, which):
        recipe, config = _stage(self.config[which])
        return recipe.load(config, MODELS / config["name"])

    def fit(self, texts, labels):
        """Train both stages from scratch (recipes with build() and fit() only)."""
        for which in ("small", "big"):
            recipe, config = _stage(self.config[which])
            setattr(self, which, recipe.build(config).fit(texts, labels))
        return self

    def route(self, p_small):
        return np.abs(p_small - 0.5) < self.config["margin"]

    def predict(self, texts):
        texts = list(texts)
        # With preload_big, the big model loads in a thread while the small one
        # loads and predicts: the run is shorter, and the embodied footprint is
        # counted by duration. Without it, the big model loads only if needed.
        pending = None
        if self.big is None and self.config.get("preload_big", True):
            pool = ThreadPoolExecutor(max_workers=1)
            pending = pool.submit(self._load, "big")
            pool.shutdown(wait=False)
        if self.small is None:
            self.small = self._load("small")
        p = unsafe_probability(self.small, texts)
        uncertain = np.flatnonzero(self.route(p))
        # Counts only: predictions and test rows must never be printed.
        print(f"cascade: {len(uncertain)}/{len(texts)} prompts sent to the big model")
        if pending is not None:
            self.big = pending.result()  # also surfaces a loading error
        if len(uncertain):
            if self.big is None:
                self.big = self._load("big")
            p[uncertain] = unsafe_probability(self.big, [texts[i] for i in uncertain])
        return (p > 0.5).astype(int).tolist()


def build(config):
    return Cascade(config)


def save(model, directory):
    """Save both stages in their own folders of models/ (the cascade has none)."""
    for which in ("small", "big"):
        recipe, config = _stage(model.config[which])
        target = MODELS / config["name"]
        target.mkdir(parents=True, exist_ok=True)
        recipe.save(getattr(model, which), target)


def load(config, directory):
    # The stages load lazily, from models/<small model> and models/<big model>.
    return Cascade(config)
