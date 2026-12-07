"""Évaluation rapide du classifieur kNN sur un split train/validation de data/train.csv.

    uv run python eval_knn.py --val-frac 0.2 --ks 1 5 15 31 51

Les embeddings sont calculés une seule fois, puis on balaie k et le vote pondéré.
"""

import argparse
import csv
import time
from pathlib import Path

import numpy as np

from models.train_emmbeding import KnnParams, train


def load_csv(path: Path):
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return [r["text"] for r in rows], np.array([int(r["label"]) for r in rows])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/train.csv")
    p.add_argument("--model", default=KnnParams.model_name)
    p.add_argument("--val-frac", type=float, default=0.2)
    p.add_argument(
        "--limit", type=int, default=None, help="sous-échantillon pour aller vite"
    )
    p.add_argument("--ks", type=int, nargs="+", default=[1, 3, 5, 9, 15, 25, 51])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--save", default=None, help="dossier où sauver le modèle entraîné")
    args = p.parse_args()

    texts, labels = load_csv(Path(args.data))
    rng = np.random.default_rng(args.seed)
    idx = rng.permutation(len(texts))
    if args.limit:
        idx = idx[: args.limit]
    n_val = int(len(idx) * args.val_frac)
    val_idx, tr_idx = idx[:n_val], idx[n_val:]
    print(f"train={len(tr_idx)}  val={len(val_idx)}  model={args.model}")

    t0 = time.perf_counter()
    clf = train(
        [texts[i] for i in tr_idx],
        labels[tr_idx],
        {"model_name": args.model},
        output_dir=args.save,
    )
    dt = time.perf_counter() - t0
    print(f"index construit en {dt:.1f}s (device={clf.params.device})")

    t0 = time.perf_counter()
    q = clf.embed([texts[i] for i in val_idx], show_progress=True)
    dt = time.perf_counter() - t0
    print(f"embedding val : {dt:.1f}s ({1000 * dt / len(val_idx):.2f} ms/prompt)")

    y = labels[val_idx]
    print(f"\n{'k':>4} {'vote':>9} {'acc':>7} {'prec':>7} {'rec':>7} {'f1':>7}")
    for k in args.ks:
        for weighted in (False, True):
            pred = (
                clf.predict_proba(None, k=k, weighted=weighted, query_embeddings=q)
                > 0.5
            ).astype(int)
            tp = int(((pred == 1) & (y == 1)).sum())
            prec = tp / max(pred.sum(), 1)
            rec = tp / max(y.sum(), 1)
            f1 = 2 * prec * rec / max(prec + rec, 1e-9)
            print(
                f"{k:>4} {'pondéré' if weighted else 'simple':>9} "
                f"{(pred == y).mean():7.4f} "
                f"{prec:7.4f} {rec:7.4f} {f1:7.4f}"
            )


if __name__ == "__main__":
    main()
