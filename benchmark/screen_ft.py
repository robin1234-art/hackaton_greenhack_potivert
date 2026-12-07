"""Screen recipes on ONE cv fold, before paying for a full cv run.

python -m benchmark.screen_ft benchmark/recipes/ft_minilm.py
python -m benchmark.screen_ft benchmark/recipes/ft_*.py --fold 1
python -m benchmark.screen_ft benchmark/recipes/ft_minilm.py --limit 2000  # smoke test

Each recipe is trained on the other folds (holdout never used) and scored on the
chosen one. Results go to a JSON file, not to benchmark/results/: only full cv
runs (python -m benchmark.run cv ...) belong there.
"""

import argparse
import json
import random
import time
from pathlib import Path

from benchmark.data import load_rows
from benchmark.run import (
    accuracy,
    accuracy_by_language,
    error_rates,
    load_recipe,
    train_and_predict,
)

BAR = 0.89  # fine-tuning is kept only if one fold reaches this accuracy


def split_fold(rows, fold, limit=None):
    """Return (train, test) for one fold, subsampled to limit training rows."""
    train = [row for row in rows if row["split"] != fold]
    test = [row for row in rows if row["split"] == fold]
    if not test or not train:
        folds = ", ".join(sorted({row["split"] for row in rows}))
        raise SystemExit(f"unknown fold {fold!r}: choose one of {folds}")
    if limit:
        rng = random.Random(0)
        train = rng.sample(train, min(limit, len(train)))
        test = rng.sample(test, min(max(1, limit // 4), len(test)))
    return train, test


def screen(build, config, train, test):
    start = time.perf_counter()
    predictions, predict_seconds = train_and_predict(build, config, train, test)
    return {
        "config": config,
        "accuracy": accuracy(test, predictions),
        "accuracy_per_language": accuracy_by_language(test, predictions),
        **error_rates(test, predictions),
        "fit_seconds": time.perf_counter() - start - predict_seconds,
        "predict_seconds": predict_seconds,
        "train_rows": len(train),
        "test_rows": len(test),
    }


def main():
    parser = argparse.ArgumentParser(prog="python -m benchmark.screen_ft")
    parser.add_argument("recipes", nargs="+", help="files in benchmark/recipes/")
    parser.add_argument("--fold", default="0")
    parser.add_argument(
        "--limit", type=int, default=None, help="subsample (smoke test)"
    )
    parser.add_argument("--out", default="screening_ft.json")
    args = parser.parse_args()

    recipes = [load_recipe(path) for path in args.recipes]  # fail before training
    cv, _ = load_rows()  # holdout rows never reach this script
    train, test = split_fold(cv, args.fold, args.limit)
    print(f"fold {args.fold}: train {len(train)}  test {len(test)}", flush=True)

    results = {}
    for recipe, config in recipes:
        name = config["name"]
        result = screen(recipe.build, config, train, test)
        results[name] = {"fold": args.fold, **result}
        Path(args.out).write_text(json.dumps(results, indent=2) + "\n")
        verdict = ""
        if not args.limit:  # a smoke test says nothing about the bar
            reached = "reached" if result["accuracy"] >= BAR else "NOT reached"
            verdict = f"  bar {BAR:.2f} {reached}"
        print(
            f"{name}: accuracy {result['accuracy']:.4f}  "
            f"fit {result['fit_seconds']:.0f}s  "
            f"predict {result['predict_seconds']:.1f}s{verdict}",
            flush=True,
        )
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
