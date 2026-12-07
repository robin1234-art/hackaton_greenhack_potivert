"""Classifieur kNN sur embeddings (sentence-transformers).

Principe :
1. On embedde les prompts d'entraînement labellisés (l'« index »).
2. On embedde le prompt à classer.
3. On cherche ses k plus proches voisins (similarité cosinus).
4. Vote majoritaire (optionnellement pondéré par la similarité) sur leurs labels.

Utilisation :
    from models.train_emmbeding import train, KnnEmbeddingClassifier
    clf = train(texts, labels, {"k": 15}, output_dir="models/knn_minilm")
    preds = clf.predict(["How do I bake bread?"])

    # À l'inférence (hors ligne) :
    clf = KnnEmbeddingClassifier.load("models/knn_minilm")
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

INDEX_FILE = (
    "index.pt"  # *.pt est ignoré par Git : les embeddings voyagent avec models/
)
PARAMS_FILE = "knn_params.json"
ENCODER_DIR = "encoder"


@dataclass
class KnnParams:
    # Petit modèle multilingue (EN, DE, ES, FR, IT, NL) : rapide et sobre.
    model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    k: int = 15
    weighted: bool = False  # True : vote pondéré par la similarité cosinus
    threshold: float = 0.5  # part (pondérée) de voisins « unsafe » pour prédire 1
    batch_size: int = 64
    max_seq_length: int | None = 256
    device: str | None = None  # None : cuda > mps > cpu
    # Fine-tuning de l'encodeur avant de construire l'index (0 epoch : aucun)
    finetune_epochs: float = 0
    finetune_lr: float = 2e-5
    finetune_batch_size: int = 64
    finetune_warmup_ratio: float = 0.1
    # Troncature pendant l'entraînement seulement (256 sature les 16 Go d'un M2)
    finetune_max_seq_length: int = 128
    # batch_hard_soft_margin | batch_all | batch_semi_hard | online_contrastive
    finetune_loss: str = "batch_hard_soft_margin"
    finetune_margin: float = 0.5  # marge en distance cosinus (0 à 2)
    finetune_pairs_per_text: int = 2  # online_contrastive : paires tirées par texte
    finetune_fp16: bool = False  # ignoré hors CUDA
    seed: int = 42


def pick_device(device: str | None = None) -> str:
    if device:
        return device
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class KnnEmbeddingClassifier:
    def __init__(
        self,
        encoder: SentenceTransformer,
        embeddings: torch.Tensor,
        labels: torch.Tensor,
        params: KnnParams,
    ):
        self.encoder = encoder
        self.embeddings = embeddings  # (N, d), normalisés L2
        self.labels = labels  # (N,), 0/1
        self.params = params

    # --- Embedding ---------------------------------------------------------
    def embed(self, texts: Sequence[str], show_progress: bool = False) -> torch.Tensor:
        return self.encoder.encode(
            list(texts),
            batch_size=self.params.batch_size,
            convert_to_tensor=True,
            normalize_embeddings=True,
            show_progress_bar=show_progress,
        )

    # --- Inférence ---------------------------------------------------------
    def predict_proba(
        self,
        texts: Sequence[str] | None,
        k: int | None = None,
        weighted: bool | None = None,
        show_progress: bool = False,
        query_embeddings: torch.Tensor | None = None,
    ) -> np.ndarray:
        """Score « unsafe » dans [0, 1] = part (pondérée) des k voisins unsafe."""
        k = k or self.params.k
        weighted = self.params.weighted if weighted is None else weighted
        if query_embeddings is not None:
            q = query_embeddings
        elif texts is not None:
            q = self.embed(texts, show_progress)
        else:
            raise ValueError("donner texts ou query_embeddings")
        q = q.to(self.embeddings.device)
        scores = []
        for start in range(0, len(q), 1024):  # par blocs pour borner la mémoire
            sims = (
                q[start : start + 1024] @ self.embeddings.T
            )  # cosinus (vecteurs normalisés)
            top_sims, top_idx = sims.topk(k, dim=1)
            neigh = self.labels[top_idx].float()
            if weighted:
                w = top_sims.clamp(min=0) + 1e-8
                scores.append((neigh * w).sum(1) / w.sum(1))
            else:
                scores.append(neigh.mean(1))
        return torch.cat(scores).cpu().numpy()

    def predict(self, texts: Sequence[str], **kwargs) -> list[int]:
        proba = self.predict_proba(texts, **kwargs)
        return (proba > self.params.threshold).astype(int).tolist()

    # --- Persistance -------------------------------------------------------
    def save(self, output_dir: str | Path) -> None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        self.encoder.save(str(out / ENCODER_DIR))
        torch.save(
            {"embeddings": self.embeddings.cpu().half(), "labels": self.labels.cpu()},
            out / INDEX_FILE,
        )
        (out / PARAMS_FILE).write_text(json.dumps(asdict(self.params), indent=2))

    @classmethod
    def load(
        cls, model_dir: str | Path, device: str | None = None
    ) -> KnnEmbeddingClassifier:
        d = Path(model_dir)
        params = KnnParams(**json.loads((d / PARAMS_FILE).read_text()))
        params.device = pick_device(device)
        encoder = SentenceTransformer(str(d / ENCODER_DIR), device=params.device)
        index = torch.load(d / INDEX_FILE, map_location=params.device)
        return cls(encoder, index["embeddings"].float(), index["labels"], params)


LOSSES = (
    "batch_hard_soft_margin",
    "batch_all",
    "batch_semi_hard",
    "online_contrastive",
)


def make_pairs(
    texts: Sequence[str], labels: Sequence[int], per_text: int, seed: int
) -> dict[str, list]:
    """Paires à la SetFit : pour chaque texte, moitié même label, moitié opposé.

    label = 1 si les deux textes ont le même label (à rapprocher), 0 sinon.
    """
    rng = np.random.default_rng(seed)
    y = np.asarray(labels)
    by_label = {c: np.flatnonzero(y == c) for c in (0, 1)}
    first, second, same = [], [], []
    for i, c in enumerate(y):
        for j in range(per_text):
            want_same = j % 2 == 0
            pool = by_label[c] if want_same else by_label[1 - c]
            other = int(rng.choice(pool))
            first.append(texts[i])
            second.append(texts[other])
            same.append(int(want_same))
    return {"sentence1": first, "sentence2": second, "label": same}


def finetune(
    encoder: SentenceTransformer,
    texts: Sequence[str],
    labels: Sequence[int],
    params: KnnParams,
    show_progress: bool = True,
) -> SentenceTransformer:
    """Fine-tune l'encodeur pour rapprocher les prompts de même label (cosinus).

    Losses (params.finetune_loss) :
    - batch_hard_soft_margin : pire positif contre pire négatif de chaque batch ;
    - batch_all : moyenne sur tous les triplets valides du batch (plus douce) ;
    - batch_semi_hard : négatifs difficiles mais pas extrêmes ;
    - online_contrastive : paires tirées au hasard (à la SetFit), seules les
      paires difficiles du batch comptent.

    Imports paresseux : l'inférence n'a besoin ni de datasets ni d'accelerate
    (groupe bench).
    """
    import tempfile

    from datasets import Dataset
    from sentence_transformers.sentence_transformer import (
        SentenceTransformerTrainer,
        SentenceTransformerTrainingArguments,
        losses,
    )
    from sentence_transformers.sentence_transformer.training_args import (
        BatchSamplers,
    )

    cosine = losses.BatchHardTripletLossDistanceFunction.cosine_distance
    name = params.finetune_loss
    loss: torch.nn.Module
    if name == "online_contrastive":
        dataset = Dataset.from_dict(
            make_pairs(texts, labels, params.finetune_pairs_per_text, params.seed)
        )
        loss = losses.OnlineContrastiveLoss(encoder, margin=params.finetune_margin)
        sampler = BatchSamplers.BATCH_SAMPLER
    else:
        dataset = Dataset.from_dict(
            {"text": list(texts), "label": [int(x) for x in labels]}
        )
        if name == "batch_hard_soft_margin":
            loss = losses.BatchHardSoftMarginTripletLoss(
                encoder, distance_metric=cosine
            )
        elif name == "batch_all":
            loss = losses.BatchAllTripletLoss(
                encoder, distance_metric=cosine, margin=params.finetune_margin
            )
        elif name == "batch_semi_hard":
            loss = losses.BatchSemiHardTripletLoss(
                encoder, distance_metric=cosine, margin=params.finetune_margin
            )
        else:
            raise ValueError(f"finetune_loss inconnue : {name} (choix : {LOSSES})")
        # Garantit plusieurs exemples par label dans chaque batch
        sampler = BatchSamplers.GROUP_BY_LABEL

    inference_max_seq_length = encoder.max_seq_length
    encoder.max_seq_length = params.finetune_max_seq_length
    with tempfile.TemporaryDirectory() as tmp:
        args = SentenceTransformerTrainingArguments(
            output_dir=tmp,
            num_train_epochs=params.finetune_epochs,
            per_device_train_batch_size=params.finetune_batch_size,
            learning_rate=params.finetune_lr,
            warmup_steps=params.finetune_warmup_ratio,  # float < 1 : ratio
            batch_sampler=sampler,
            fp16=params.finetune_fp16 and torch.cuda.is_available(),
            save_strategy="no",
            report_to="none",
            logging_steps=50,
            disable_tqdm=not show_progress,
            seed=params.seed,
        )
        trainer = SentenceTransformerTrainer(
            model=encoder, args=args, train_dataset=dataset, loss=loss
        )
        trainer.train()
    encoder.max_seq_length = inference_max_seq_length
    return encoder


def train(
    texts: Sequence[str],
    labels: Sequence[int],
    hyperparams: dict | KnnParams | None = None,
    output_dir: str | Path | None = None,
    show_progress: bool = True,
) -> KnnEmbeddingClassifier:
    """Construit l'index kNN : embedde les textes d'entraînement et garde leurs labels.

    Args:
        texts: prompts d'entraînement.
        labels: labels 0 (safe) / 1 (unsafe), même ordre que texts.
        hyperparams: dict ou KnnParams (model_name, k, weighted, threshold, ...).
        output_dir: si donné, sauvegarde encodeur + index pour une inférence hors ligne.
    """
    if len(texts) != len(labels):
        raise ValueError("texts et labels doivent avoir la même longueur")
    params = (
        hyperparams
        if isinstance(hyperparams, KnnParams)
        else KnnParams(**(hyperparams or {}))
    )
    params.device = pick_device(params.device)

    encoder = SentenceTransformer(params.model_name, device=params.device)
    if params.max_seq_length:
        encoder.max_seq_length = params.max_seq_length
    if params.finetune_epochs > 0:
        finetune(encoder, texts, labels, params, show_progress=show_progress)

    clf = KnnEmbeddingClassifier(encoder, torch.empty(0), torch.empty(0), params)
    clf.embeddings = clf.embed(texts, show_progress=show_progress)
    clf.labels = torch.as_tensor(
        np.asarray(labels), dtype=torch.long, device=clf.embeddings.device
    )

    if output_dir is not None:
        clf.save(output_dir)
    return clf
