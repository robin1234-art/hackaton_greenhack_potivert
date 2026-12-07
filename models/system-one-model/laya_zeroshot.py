"""Laya-multilingual, zero-shot: asks system_one.QUESTION, no training.

Loads the weights from models/laya-multilingual/ only (never the Hub).
Device: CUDA, else MPS, else CPU, unless CONFIG["device"] names one.
"""

import functools
import sys
from pathlib import Path

# This folder's name has hyphens, so it is no Python package: put it on the
# import path to reach system_one.py, whichever way the recipe is loaded.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from system_one import QUESTION, QUESTION_ID, label  # noqa: E402

MODEL_DIR = Path(__file__).resolve().parents[1] / "laya-multilingual"

CONFIG = {"name": "laya_zeroshot", "device": None, "batch_size": 32}


@functools.cache
def load_agent(device):
    # cv calls build() once per fold: load the 650 MB checkpoint only once.
    if not (MODEL_DIR / "model.safetensors").is_file():
        raise SystemExit(f"{MODEL_DIR} has no model.safetensors: download it first")
    import laya  # imported here so that other recipes don't need torch

    return laya.load(str(MODEL_DIR), device=device)


class LayaZeroShot:
    def __init__(self, config):
        self.config = config
        self.agent = load_agent(config["device"])

    def fit(self, texts, labels):
        pass  # zero-shot: the training rows are not used

    def predict(self, texts):
        results = self.agent.predict_batch(
            list(texts),
            {QUESTION_ID: QUESTION},
            batch_size=self.config["batch_size"],
            sort_by_length=len(texts) > self.config["batch_size"],
        )
        return [label(r["answers"][QUESTION_ID]["probabilities"]) for r in results]


def build(config):
    return LayaZeroShot(config)
