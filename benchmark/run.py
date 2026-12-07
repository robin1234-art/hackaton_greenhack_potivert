"""Evaluate a recipe and compare the results of the team.

python -m benchmark.run cv benchmark/recipes/<recipe>.py
python -m benchmark.run holdout benchmark/recipes/<recipe>.py
python -m benchmark.run leaderboard

A recipe is a Python file with a CONFIG dict (with a "name") and a
build(config) function returning an object with fit(texts, labels) and
predict(texts) -> one 0 or 1 per text.
"""

import argparse
import copy
import importlib.util
import json
import platform
import re
import statistics
import subprocess
import time
from datetime import datetime
from pathlib import Path

from benchmark.data import ROOT, load_rows, meta, sha256

RESULTS = ROOT / "results"


def load_recipe(path):
    path = Path(path)
    if not path.is_file():
        raise SystemExit(f"{path} not found")
    spec = importlib.util.spec_from_file_location(path.stem, path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"{path} is not a Python file")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    config = module.CONFIG
    if not re.fullmatch(r"[A-Za-z0-9_-]+", config.get("name", "")):
        raise SystemExit('CONFIG["name"] must use only letters, digits, _ and -')
    json.dumps(config)  # fail before training if the result can't be saved
    return module.build, config


def train_and_predict(build, config, train, test):
    """Fit a new model on train; return its predictions on test and their duration."""
    model = build(copy.deepcopy(config))
    model.fit([row["text"] for row in train], [row["label"] for row in train])
    texts = [row["text"] for row in test]  # labels never reach predict()
    start = time.perf_counter()
    predictions = list(model.predict(texts))
    seconds = time.perf_counter() - start
    if len(predictions) != len(test) or any(p not in (0, 1) for p in predictions):
        raise SystemExit("predict() must return exactly one 0 or 1 per text")
    return [int(p) for p in predictions], seconds


def accuracy(rows, predictions):
    return sum(
        row["label"] == p for row, p in zip(rows, predictions, strict=True)
    ) / len(rows)


def accuracy_by_language(rows, predictions):
    pairs: dict[str, list] = {}
    for row, prediction in zip(rows, predictions, strict=True):
        pairs.setdefault(row["lang"], []).append((row, prediction))
    return {lang: accuracy(*zip(*pairs[lang], strict=True)) for lang in sorted(pairs)}


def cross_validate(build, config, rows):
    scores, seen, predictions, seconds = [], [], [], 0.0
    for fold in sorted({row["split"] for row in rows}):
        train = [row for row in rows if row["split"] != fold]
        test = [row for row in rows if row["split"] == fold]
        output, duration = train_and_predict(build, config, train, test)
        scores.append(accuracy(test, output))
        print(f"fold {fold}: {scores[-1]:.4f}", flush=True)
        seen += test
        predictions += output
        seconds += duration
    return {
        "accuracy": statistics.mean(scores),
        "accuracy_std": statistics.stdev(scores),
        "accuracy_per_fold": scores,
        "accuracy_per_language": accuracy_by_language(seen, predictions),
        "predict_seconds_per_1000": 1000 * seconds / len(seen),
    }


def evaluate_holdout(build, config, train, test):
    predictions, seconds = train_and_predict(build, config, train, test)
    return {
        "accuracy": accuracy(test, predictions),
        "accuracy_per_language": accuracy_by_language(test, predictions),
        "predict_seconds_per_1000": 1000 * seconds / len(test),
    }


def git(*args):
    done = subprocess.run(
        ["git", *args], capture_output=True, check=False, text=True, cwd=ROOT
    )
    return done.stdout.strip()


def save(kind, recipe, config, scores):
    now = datetime.now().astimezone()
    author = git("config", "user.name") or "unknown"
    record = {
        "kind": kind,
        "name": config["name"],
        "author": author,
        "date": now.isoformat(timespec="seconds"),
        "recipe": Path(recipe).as_posix(),
        "recipe_sha256": sha256(recipe),
        "config": config,
        "git_commit": git("rev-parse", "--short", "HEAD"),
        "git_dirty": bool(git("status", "--porcelain")),
        "splits_sha256": meta()["splits_sha256"],
        "machine": f"{platform.system()} {platform.machine()}",
        **scores,
    }
    slug = re.sub(r"[^A-Za-z0-9]+", "-", author).strip("-")
    path = RESULTS / config["name"] / f"{now:%Y%m%d-%H%M%S-%f}_{kind}_{slug}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return path


def leaderboard():
    records = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in RESULTS.glob("*/*.json")
    ]
    if not records:
        print("No results yet.")
        return
    current = meta()["splits_sha256"]
    for kind in ("cv", "holdout"):
        ranked = sorted(
            (r for r in records if r["kind"] == kind),
            key=lambda r: r["accuracy"],
            reverse=True,
        )
        if not ranked:
            continue
        print(f"\n{kind}")
        print(f"{'accuracy':>8}  {'std':>6}  {'s/1000':>8}  name / author / date")
        for r in ranked:
            std = f"{r['accuracy_std']:.4f}" if "accuracy_std" in r else "-"
            stale = "" if r["splits_sha256"] == current else "  [OTHER SPLITS]"
            print(
                f"{r['accuracy']:8.4f}  {std:>6}  "
                f"{r['predict_seconds_per_1000']:8.3f}  "
                f"{r['name']} / {r['author']} / {r['date'][:16]}{stale}"
            )


def main():
    parser = argparse.ArgumentParser(prog="python -m benchmark.run")
    commands = parser.add_subparsers(dest="command", required=True)
    for name, text in (
        ("cv", "5-fold cross-validation on the 90 %%"),
        ("holdout", "train on the 90 %%, score the 10 %% (finalists only)"),
    ):
        commands.add_parser(name, help=text).add_argument("recipe")
    commands.add_parser("leaderboard", help="rank the saved results")
    args = parser.parse_args()

    if args.command == "leaderboard":
        leaderboard()
        return
    build, config = load_recipe(args.recipe)
    cv, holdout = load_rows()
    print(f"splits: seed {meta()['seed']}")
    if args.command == "cv":
        scores = cross_validate(build, config, cv)
    else:
        scores = evaluate_holdout(build, config, cv, holdout)
    path = save(args.command, args.recipe, config, scores)
    print(f"accuracy: {scores['accuracy']:.4f}")
    print(f"saved {path.relative_to(ROOT.parent)}")


if __name__ == "__main__":
    main()
