"""Evaluate a recipe and compare the results of the team.

python -m benchmark.run cv benchmark/recipes/<recipe>.py
python -m benchmark.run holdout benchmark/recipes/<recipe>.py
python -m benchmark.run train benchmark/recipes/<recipe>.py [--all]
python -m benchmark.run check
python -m benchmark.run leaderboard

A recipe is a file in benchmark/recipes/ with:
- a CONFIG dict (with a "name");
- build(config), returning an object with fit(texts, labels) and
  predict(texts) -> one 0 or 1 per text;
- save(model, directory) and load(config, directory), used to submit it.
"""

import argparse
import copy
import importlib
import json
import platform
import re
import statistics
import subprocess
import time
from datetime import datetime
from pathlib import Path

from benchmark.data import RESULTS, ROOT, load_rows, meta, sha256

MODELS = ROOT.parent / "models"
# GWP_ref in grams of CO2e. Deduced from the official leaderboard, where
# 1 - impact score equals the GWP in grams on every row.
CO2_REF_GRAMS = 1.0


def load_recipe(path):
    path = Path(path)
    if not path.is_file() or path.resolve().parent != ROOT / "recipes":
        raise SystemExit(f"{path} is not a file in benchmark/recipes/")
    # Same module name as in my_eval.py, so that saved objects can be loaded there.
    module = importlib.import_module(f"benchmark.recipes.{path.stem}")
    config = module.CONFIG
    if not re.fullmatch(r"[A-Za-z0-9_-]+", config.get("name", "")):
        raise SystemExit('CONFIG["name"] must use only letters, digits, _ and -')
    json.dumps(config)  # fail before training if the result can't be saved
    return module, config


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


def language_summary(per_language):
    """Every language weighs the same: the test mix may differ from ours."""
    return {
        "accuracy_macro_language": statistics.mean(per_language.values()),
        "accuracy_worst_language": min(per_language.values()),
    }


def error_rates(rows, predictions):
    """Share of safe prompts flagged (false positives) and unsafe ones missed."""

    def wrong(label):
        outputs = [
            p for row, p in zip(rows, predictions, strict=True) if row["label"] == label
        ]
        return sum(p != label for p in outputs) / len(outputs)

    return {"false_positive_rate": wrong(0), "false_negative_rate": wrong(1)}


def estimated_score(accuracy, co2_grams, co2_ref):
    """The official ranking formula, applied to our own measures."""
    return accuracy * max(0.0, 1 - co2_grams / co2_ref)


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
        "accuracy_per_language": (
            per_language := accuracy_by_language(seen, predictions)
        ),
        **language_summary(per_language),
        **error_rates(seen, predictions),
        "predict_seconds_per_1000": 1000 * seconds / len(seen),
    }


def evaluate_holdout(build, config, train, test):
    predictions, seconds = train_and_predict(build, config, train, test)
    return {
        "accuracy": accuracy(test, predictions),
        "accuracy_per_language": (
            per_language := accuracy_by_language(test, predictions)
        ),
        **language_summary(per_language),
        **error_rates(test, predictions),
        "predict_seconds_per_1000": 1000 * seconds / len(test),
    }


def train_model(recipe, config, rows):
    """Fit on rows and save the model where my_eval.py will load it."""
    if not (hasattr(recipe, "save") and hasattr(recipe, "load")):
        raise SystemExit("The recipe needs save() and load() to be submitted")
    model = recipe.build(copy.deepcopy(config))
    model.fit([row["text"] for row in rows], [row["label"] for row in rows])
    directory = MODELS / config["name"]
    directory.mkdir(parents=True, exist_ok=True)
    recipe.save(model, directory)
    return directory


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


def print_checks(records, current):
    """Energy of each check, with the score if its recipe also has a cv result."""

    def key(record):
        return record["name"], json.dumps(record["config"], sort_keys=True)

    accuracies = {
        key(r): r["accuracy"]
        for r in sorted(records, key=lambda r: r["date"])  # latest wins
        if r["kind"] == "cv" and r["splits_sha256"] == current
    }
    lines = []
    for r in (r for r in records if r["kind"] == "check"):
        cv = accuracies.get(key(r))
        score = None
        if cv is not None:
            score = estimated_score(cv, r["co2_grams"], CO2_REF_GRAMS)
        lines.append((score, cv, r))
    if not lines:
        return

    print("\ncheck (compare on the same machine only)")
    print(
        f"{'score':>6}  {'cv acc':>6}  {'g CO2':>9}  {'Wh':>8}  {'seconds':>8}  "
        "name / author / machine"
    )
    for score, cv, r in sorted(
        lines, key=lambda line: (-(line[0] or 0), line[2]["co2_grams"])
    ):
        print(
            f"{'-' if score is None else f'{score:.4f}':>6}  "
            f"{'-' if cv is None else f'{cv:.4f}':>6}  "
            f"{r['co2_grams']:9.5f}  {r['energy_wh']:8.4f}  {r['total_seconds']:8.2f}  "
            f"{r['name']} / {r['author']} / {r['machine']}"
        )
    print(
        f"score: CO2_ref = {CO2_REF_GRAMS:g} g, optimistic "
        "(our CO2 is lower than the official one)"
    )


def leaderboard():
    records = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in RESULTS.glob("*/*.json")
    ]
    if not records:
        print("No results yet.")
        return
    current = meta()["splits_sha256"]
    print_checks(records, current)
    for kind in ("cv", "holdout"):
        ranked = sorted(
            (r for r in records if r["kind"] == kind),
            key=lambda r: r["accuracy"],
            reverse=True,
        )
        if not ranked:
            continue
        print(f"\n{kind}")
        print(
            f"{'accuracy':>8}  {'std':>6}  {'FP':>6}  {'FN':>6}  {'s/1000':>8}  "
            "name / author / date"
        )
        for r in ranked:
            std = f"{r['accuracy_std']:.4f}" if "accuracy_std" in r else "-"
            stale = "" if r["splits_sha256"] == current else "  [OTHER SPLITS]"
            fp, fn = (
                f"{r[field]:.4f}" if field in r else "-"  # absent from older results
                for field in ("false_positive_rate", "false_negative_rate")
            )
            print(
                f"{r['accuracy']:8.4f}  {std:>6}  {fp:>6}  {fn:>6}  "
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
    train = commands.add_parser("train", help="train on the 90 %% and save to models/")
    train.add_argument("recipe")
    train.add_argument(
        "--all",
        action="store_true",
        help="train on all of train.csv, holdout included, for the final submission",
    )
    commands.add_parser("check", help="run my_eval.py like the evaluation does")
    commands.add_parser("leaderboard", help="rank the saved results")
    args = parser.parse_args()

    if args.command == "leaderboard":
        leaderboard()
        return
    if args.command == "check":
        from benchmark.check import check_submission

        name = importlib.import_module("my_eval").RECIPE  # what would be submitted
        path = ROOT / "recipes" / f"{name}.py"
        _, config = load_recipe(path)
        scores = check_submission(load_rows()[0])  # never the holdout
        save("check", path.relative_to(ROOT.parent), config, scores)
        print(
            f"{scores['total_seconds']:.2f} s, {scores['energy_wh']:.4f} Wh, "
            f"{scores['co2_grams']:.5f} g CO2"
        )
        return
    recipe, config = load_recipe(args.recipe)
    cv, holdout = load_rows()
    if args.command == "train":
        rows = cv + holdout if args.all else cv
        directory = train_model(recipe, config, rows)
        print(f"trained on {len(rows)} prompts")
        print(f"saved {directory.relative_to(ROOT.parent)}")
        return
    print(f"splits: seed {meta()['seed']}")
    if args.command == "cv":
        scores = cross_validate(recipe.build, config, cv)
    else:
        scores = evaluate_holdout(recipe.build, config, cv, holdout)
    path = save(args.command, args.recipe, config, scores)
    print(f"accuracy: {scores['accuracy']:.4f}")
    print(f"saved {path.relative_to(ROOT.parent)}")


if __name__ == "__main__":
    main()
