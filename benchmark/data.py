"""Load train.csv together with the committed splits."""

import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TRAIN = ROOT.parent / "data" / "train.csv"
SPLITS = ROOT / "splits.csv"
META = ROOT / "splits.meta.json"
HOLDOUT = "holdout"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def load_rows():
    """Return (cv_rows, holdout_rows), each row a dict: id, text, label, lang, split."""
    if not TRAIN.is_file():
        raise SystemExit(f"{TRAIN} not found: download train.csv (see README.md)")
    if sha256(TRAIN) != json.loads(META.read_text(encoding="utf-8"))["train_sha256"]:
        raise SystemExit("train.csv differs from the one used to build splits.csv")
    splits = {row["id"]: row for row in read_csv(SPLITS)}
    cv, holdout = [], []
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
