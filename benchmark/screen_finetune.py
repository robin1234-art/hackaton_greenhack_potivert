"""Quick screening of fine-tuning variants on ONE cv fold, before a full cv run.

python -m benchmark.screen_finetune --fold 0
python -m benchmark.screen_finetune --variants base batch_all --set finetune_fp16=true
python -m benchmark.screen_finetune --limit 2000  # smoke test

For each variant: fine-tune on the other folds (holdout never used), embed the
fold, then score the kNN for several k and a logistic regression on the same
embeddings (does the fine-tuned space separate the classes, even if the local
vote does not?). Results go to a JSON file, not to benchmark/results/: only
full cv runs (python -m benchmark.run cv ...) belong there.
"""

import argparse
import gc
import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

from benchmark.data import load_rows
from benchmark.recipes.knn_finetuned import CONFIG
from models.train_emmbeding import train

BASE: dict[str, Any] = {k: v for k, v in CONFIG.items() if k != "name"}
VARIANTS: dict[str, dict[str, Any]] = {
    "base": {"finetune_epochs": 0},
    "batch_hard": {"finetune_loss": "batch_hard_soft_margin"},
    "batch_all": {"finetune_loss": "batch_all"},
    "batch_semi_hard": {"finetune_loss": "batch_semi_hard"},
    "online_contrastive": {"finetune_loss": "online_contrastive"},
}


def parse_value(text):
    try:
        return json.loads(text)  # numbers, true/false, null
    except json.JSONDecodeError:
        return text


def free_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif torch.backends.mps.is_available():
        torch.mps.empty_cache()


def screen(name, params, train_rows, test_rows, ks):
    texts = [r["text"] for r in train_rows]
    labels = [r["label"] for r in train_rows]
    y = np.array([r["label"] for r in test_rows])

    start = time.perf_counter()
    clf = train(texts, labels, params, show_progress=False)
    fit_seconds = time.perf_counter() - start
    queries = clf.embed([r["text"] for r in test_rows])

    knn = {}
    for k in ks:
        for weighted in (False, True):
            proba = clf.predict_proba(
                None, k=k, weighted=weighted, query_embeddings=queries
            )
            key = f"k{k}_{'weighted' if weighted else 'simple'}"
            knn[key] = float(((proba > 0.5).astype(int) == y).mean())

    head = LogisticRegression(C=1.0, max_iter=2000)
    head.fit(clf.embeddings.float().cpu().numpy(), labels)
    logreg = float((head.predict(queries.float().cpu().numpy()) == y).mean())

    del clf, queries
    free_memory()
    best = max(knn, key=knn.__getitem__)
    print(
        f"{name:>20}  knn {knn[best]:.4f} ({best})  logreg {logreg:.4f}  "
        f"fit {fit_seconds:.0f}s",
        flush=True,
    )
    return {
        "params": params,
        "fit_seconds": fit_seconds,
        "knn_accuracy": knn,
        "best_knn": best,
        "logreg_accuracy": logreg,
    }


def main():
    parser = argparse.ArgumentParser(prog="python -m benchmark.screen_finetune")
    parser.add_argument("--fold", default="0")
    parser.add_argument(
        "--variants",
        nargs="+",
        default=["base", "batch_hard", "batch_all", "online_contrastive"],
        choices=sorted(VARIANTS),
    )
    parser.add_argument(
        "--set",
        nargs="*",
        default=[],
        metavar="KEY=VALUE",
        help="override a parameter for every variant, e.g. finetune_fp16=true",
    )
    parser.add_argument("--ks", type=int, nargs="+", default=[1, 5, 15, 31, 51])
    parser.add_argument(
        "--limit", type=int, default=None, help="subsample (smoke test)"
    )
    parser.add_argument("--out", default="screening.json")
    args = parser.parse_args()

    overrides = {}
    for item in args.set:  # KnnParams rejects unknown keys
        key, _, value = item.partition("=")
        overrides[key] = parse_value(value)

    cv, _ = load_rows()  # holdout rows never reach this script
    train_rows = [r for r in cv if r["split"] != args.fold]
    test_rows = [r for r in cv if r["split"] == args.fold]
    if args.limit:
        rng = random.Random(0)
        train_rows = rng.sample(train_rows, min(args.limit, len(train_rows)))
        test_rows = rng.sample(test_rows, min(args.limit // 4, len(test_rows)))
    print(f"fold {args.fold}: train {len(train_rows)}  test {len(test_rows)}")

    results = {}
    for name in args.variants:
        params = {**BASE, **VARIANTS[name], **overrides}
        results[name] = screen(name, params, train_rows, test_rows, args.ks)
        Path(args.out).write_text(json.dumps(results, indent=2) + "\n")
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
