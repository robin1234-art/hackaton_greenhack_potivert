"""Load the training set together with the splits.

Two datasets, picked with the BENCH_DATASET environment variable:

- v1 (default): data/train.csv, splits.csv, splits.meta.json
- v2: data/train_v2.csv, splits_v2.csv, splits_v2.meta.json

The splits CSV is generated locally (benchmark.make_splits); the meta file
(committed) pins its content.

Synthetic rows (data/synth/*.csv) are never validated on. Each one names the
real prompt it comes from (source_id) and inherits that prompt's split, so a
translation of a validation or holdout prompt never reaches training for it.
"""

import csv
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "data"
SAMPLE = DATA / "sample.csv"
SYNTH = DATA / "synth"
HOLDOUT = "holdout"

DATASETS = {
    "v1": {
        "train": DATA / "train.csv",
        "splits": ROOT / "splits.csv",
        "meta": ROOT / "splits.meta.json",
        "languages": ["en", "de", "es", "fr", "it", "nl"],
    },
    "v2": {
        "train": DATA / "train_v2.csv",
        "splits": ROOT / "splits_v2.csv",
        "meta": ROOT / "splits_v2.meta.json",
        "languages": ["en", "de", "es", "fr", "it", "nl"]
        + ["zh", "ja", "ko", "th", "ar", "hi"],
    },
}
DATASET = os.environ.get("BENCH_DATASET", "v1")
if DATASET not in DATASETS:
    raise SystemExit(f"BENCH_DATASET must be one of {sorted(DATASETS)}, not {DATASET}")
TRAIN = DATASETS[DATASET]["train"]
SPLITS = DATASETS[DATASET]["splits"]
META = DATASETS[DATASET]["meta"]
LANGUAGES = DATASETS[DATASET]["languages"]
# Results of different datasets are never compared: separate folders.
RESULTS = ROOT / ("results" if DATASET == "v1" else f"results_{DATASET}")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def meta():
    return json.loads(META.read_text(encoding="utf-8"))


def load_rows():
    """Return (cv_rows, holdout_rows), each row a dict: id, text, label, lang, split."""
    if not TRAIN.is_file():
        raise SystemExit(f"{TRAIN} not found: download it (see README.md)")
    if sha256(TRAIN) != meta()["train_sha256"]:
        raise SystemExit(f"{TRAIN.name} differs from the one the splits came from")
    if not SPLITS.is_file() or sha256(SPLITS) != meta()["splits_sha256"]:
        raise SystemExit(f"{SPLITS.name} missing or stale: run benchmark.make_splits")
    splits = {row["id"]: row for row in read_csv(SPLITS)}
    cv: list[dict] = []
    holdout: list[dict] = []
    for row in read_csv(TRAIN):
        split = splits[row["id"]]["split"]
        (holdout if split == HOLDOUT else cv).append(
            {
                "id": row["id"],
                "text": row["text"],
                "label": int(row["label"]),
                "lang": splits[row["id"]]["lang"],
                "split": split,
            }
        )
    return cv, holdout


def load_synthetic(*paths):
    """Synthetic rows from data/synth CSVs (id, text, label, lang, source_id,
    method), each with the split of its source prompt.

    Train on a synthetic row only where its source would be trained on: for
    validation fold k, keep rows whose split is neither k nor the holdout.
    """
    splits = {row["id"]: row["split"] for row in read_csv(SPLITS)}
    rows = []
    for path in paths:
        for row in read_csv(path):
            if row["source_id"] not in splits:
                raise SystemExit(f"{path}: unknown source_id {row['source_id']}")
            rows.append(
                {
                    "id": row["id"],
                    "text": row["text"],
                    "label": int(row["label"]),
                    "lang": row["lang"],
                    "split": splits[row["source_id"]],
                    "source_id": row["source_id"],
                    "method": row.get("method", ""),
                }
            )
    return rows


def synthetic_for_training(rows, validation_split=None):
    """Synthetic rows allowed in training when validating on validation_split
    (None: the final model, trained on everything)."""
    if validation_split is None:
        return rows
    return [r for r in rows if r["split"] not in (validation_split, HOLDOUT)]
