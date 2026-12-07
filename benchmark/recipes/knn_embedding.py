"""kNN on sentence-transformers embeddings: majority vote of the k nearest
training prompts (cosine similarity). See models/train_emmbeding.py."""

from models.train_emmbeding import KnnEmbeddingClassifier, train

CONFIG = {
    "name": "knn_embedding",
    "model_name": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    "k": 15,
    "weighted": True,
    "threshold": 0.5,
    "max_seq_length": 256,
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
    model.clf.save(directory)  # encoder and index, so loading works offline


def load(config, directory):
    return KnnEmbeddingClassifier.load(directory)
