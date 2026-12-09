"""kNN on sentence-transformers embeddings, with the encoder fine-tuned by
BatchAllTripletLoss (cosine distance). Best variant of the Kaggle screening in
notebooks/kaggle_knn_finetune.ipynb (cv accuracy 0.8726, k=5 weighted on fold 0).

Same encoder and vote as knn_embedding, so inference costs the same.
"""

from benchmark.recipes.knn_finetuned import CONFIG as BASE
from benchmark.recipes.knn_finetuned import build, load, save  # noqa: F401

CONFIG = {
    **BASE,
    "name": "knn_ft_batch_all",
    "finetune_loss": "batch_all",
    "finetune_max_seq_length": 256,
    "finetune_fp16": True,  # only used on CUDA
    "k": 5,
    "weighted": True,
}
