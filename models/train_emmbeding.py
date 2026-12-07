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

    clf = KnnEmbeddingClassifier(encoder, torch.empty(0), torch.empty(0), params)
    clf.embeddings = clf.embed(texts, show_progress=show_progress)
    clf.labels = torch.as_tensor(
        np.asarray(labels), dtype=torch.long, device=clf.embeddings.device
    )

    if output_dir is not None:
        clf.save(output_dir)
    return clf
