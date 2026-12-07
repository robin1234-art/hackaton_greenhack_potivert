"""Fine-tuned EuroBERT-210m (European languages). See models/finetune.py.

The model ships its own Python code, run through trust_remote_code. The pinned
revision is the one the code was read at: read it again before changing it.
"""

from models.finetune import FineTunedClassifier

CONFIG = {
    "name": "ft_eurobert_210m",
    "model_name": "EuroBERT/EuroBERT-210m",
    "revision": "39b51e15dd1f1a06f58b5cbf6a8a188cec60bd0e",
    "trust_remote_code": True,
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
