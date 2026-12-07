"""Fine-tuned multilingual MiniLM (118M parameters): the cheap reference.
See models/finetune.py."""

from models.finetune import FineTunedClassifier

CONFIG = {
    "name": "ft_minilm",
    "model_name": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    "revision": "e8f8c211226b894fcb81acc59f3b34ba3efd5f42",
    "max_length": 256,
    "epochs": 3,
    "batch_size": 32,
    "lr": 3e-5,
    "seed": 42,
}


def build(config):
    return FineTunedClassifier(config)


def save(model, directory):
    model.save(directory)


def load(config, directory):
    return FineTunedClassifier.load(config, directory)
