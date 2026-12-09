"""Score a recipe on the v2 dataset by language, or train it on all of v2.

v2 holds v1's 25,000 prompts (renumbered) plus 1,700 in six new languages. The
benchmark pins v1's train.csv, so v2 lives outside the repository:

    python -m notebooks.train_v2 cv tfidf_word_char_svc
    python -m notebooks.train_v2 train tfidf_word_char_svc   # writes models/<name>/

--translations zh,ja adds the prompts notebooks.translate --v2 wrote, labelled
like their source; in CV only those whose source is in the training folds.

The CV here is a plain stratified 5-fold on language x label: near-duplicates
can cross folds, so expect it to read a little high.
"""

import argparse
import copy
import csv
import importlib
import os
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from py3langid.langid import MODEL_FILE, LanguageIdentifier
from sklearn.model_selection import StratifiedKFold

TRAIN_V2 = Path(
    os.environ.get("POTIVERT_TRAIN_V2")
    or Path.home() / ".cache" / "potivert" / "train_v2.csv"
)
LANGUAGES = ["en", "de", "es", "fr", "it", "nl", "zh", "ja", "ko", "th", "ar", "hi"]
MODELS = Path(__file__).resolve().parent.parent / "models"


def load_v2():
    csv.field_size_limit(2**31 - 1)
    with TRAIN_V2.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    identifier = LanguageIdentifier.from_model_file(MODEL_FILE)
    identifier.set_languages(LANGUAGES)
    texts = [row["text"] for row in rows]
    labels = np.array([int(row["label"]) for row in rows])
    langs = np.array([identifier.classify(text)[0] for text in texts])
    return texts, labels, langs


def load_translations(targets):
    """Return (source row number, text) pairs from notebooks.translate --v2."""
    from notebooks.translate import read_translations

    pairs = []
    for target in targets:
        done = read_translations("en", target, v2=True)
        print(f"en->{target}: {len(done)} translations")
        pairs += [(int(i), text) for i, text in done.items()]
    return pairs


def with_translations(texts, labels, rows, pairs):
    keep = set(rows)
    extra = [(i, text) for i, text in pairs if i in keep]
    return (
        [texts[i] for i in rows] + [text for _, text in extra],
        np.concatenate([labels[rows], labels[[i for i, _ in extra]]]).astype(int),
    )


def cross_validate(recipe, texts, labels, langs, pairs):
    strata = [f"{lang}{label}" for lang, label in zip(langs, labels, strict=True)]
    folds = StratifiedKFold(5, shuffle=True, random_state=0).split(texts, strata)
    predicted = np.zeros_like(labels)
    for fold, (train, test) in enumerate(folds):
        start = time.time()
        model = recipe.build(copy.deepcopy(recipe.CONFIG))
        model.fit(*with_translations(texts, labels, train, pairs))
        predicted[test] = model.predict([texts[i] for i in test])
        print(f"fold {fold}: {time.time() - start:.0f} s", flush=True)
    by_lang = defaultdict(list)
    for lang, ok in zip(langs, predicted == labels, strict=True):
        by_lang[lang].append(ok)
    for lang in LANGUAGES:
        print(f"  {lang}: {np.mean(by_lang[lang]):.4f}  (n={len(by_lang[lang])})")
    print(f"accuracy {np.mean(predicted == labels):.4f}")
    print(f"by language {np.mean([np.mean(v) for v in by_lang.values()]):.4f}")


def main():
    parser = argparse.ArgumentParser(prog="python -m notebooks.train_v2")
    parser.add_argument("command", choices=["cv", "train"])
    parser.add_argument("recipe", help="a file name in benchmark/recipes/")
    parser.add_argument("--translations", default="", help="e.g. zh,ja,th,ar,hi")
    args = parser.parse_args()
    recipe = importlib.import_module(f"benchmark.recipes.{args.recipe}")
    texts, labels, langs = load_v2()
    pairs = load_translations([t for t in args.translations.split(",") if t])
    if args.command == "cv":
        cross_validate(recipe, texts, labels, langs, pairs)
        return
    model = recipe.build(copy.deepcopy(recipe.CONFIG))
    model.fit(*with_translations(texts, labels, np.arange(len(texts)), pairs))
    directory = MODELS / recipe.CONFIG["name"]
    directory.mkdir(parents=True, exist_ok=True)
    recipe.save(model, directory)
    print(f"saved {directory}")


if __name__ == "__main__":
    main()
