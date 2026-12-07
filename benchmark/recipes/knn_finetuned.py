"""kNN on sentence-transformers embeddings, after fine-tuning the encoder on the
training fold with BatchHardSoftMarginTripletLoss (cosine distance).

Same encoder and vote as knn_embedding, so the two scores compare directly.
"""

from models.train_emmbeding import KnnEmbeddingClassifier, train

CONFIG = {
    "name": "knn_finetuned",
    "model_name": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    "k": 15,
    "weighted": True,
    "threshold": 0.5,
    "max_seq_length": 256,
    "finetune_epochs": 1,
    "finetune_lr": 2e-5,
    "finetune_batch_size": 64,
    "finetune_warmup_ratio": 0.1,
    "finetune_max_seq_length": 128,
    "seed": 42,
}


class KnnRecipe:
    def __init__(self, config):
        self.params = {k: v for k, v in config.items() if k != "name"}
        self.clf = None

    def fit(self, texts, labels):
        self.clf = train(texts, labels, self.params, show_progress=False)
        return self

    def predict(self, texts):
        if self.clf is None:
            raise RuntimeError("call fit() before predict()")
        return self.clf.predict(texts)


def build(config):
    return KnnRecipe(config)


def save(model, directory):
    model.clf.save(directory)  # fine-tuned encoder and index, loads offline


def load(config, directory):
    return KnnEmbeddingClassifier.load(directory)
