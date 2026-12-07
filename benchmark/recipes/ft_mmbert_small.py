"""Fine-tuned mmBERT-small, a multilingual ModernBERT. See models/finetune.py."""

from models.finetune import FineTunedClassifier

CONFIG = {
    "name": "ft_mmbert_small",
    "model_name": "jhu-clsp/mmBERT-small",
    "revision": "abc32620dd4f6ab06f5fbe905dc25f310618e09f",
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
