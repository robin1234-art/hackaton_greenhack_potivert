"""Build splits.csv: 10 % holdout, then 5 folds on the remaining 90 %.

Run once per clone. The result must match the hash in splits.meta.json: other
splits would make results incomparable. To change them on purpose, delete
splits.meta.json first.

Both cuts are stratified on label x language, and near-duplicate texts always
land on the same side.
"""

import csv
import json

import numpy as np
from py3langid.langid import MODEL_FILE, LanguageIdentifier
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold

from benchmark.data import HOLDOUT, META, SPLITS, TRAIN, meta, read_csv, sha256

SEED = 42
FOLDS = 5
LANGUAGES = ["en", "de", "es", "fr", "it", "nl"]
SIMILARITY = 0.7  # cosine similarity of character 5-gram TF-IDF vectors


def detect_languages(texts):
    identifier = LanguageIdentifier.from_model_file(MODEL_FILE)
    identifier.set_languages(LANGUAGES)
    return [identifier.classify(text)[0] for text in texts]


def near_duplicate_groups(texts):
    """Give the same group number to texts linked by a chain of similar pairs."""
    vectorizer = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(5, 5), min_df=2, dtype=np.float32
    )
    vectors = vectorizer.fit_transform(texts)
    left, right = [], []
    for start in range(0, len(texts), 1000):  # in batches to bound memory
        similarity = (vectors[start : start + 1000] @ vectors.T).tocoo()
        close = similarity.data >= SIMILARITY
        left.extend(similarity.row[close] + start)
        right.extend(similarity.col[close])
    graph = coo_matrix((np.ones(len(left)), (left, right)), shape=(len(texts),) * 2)
    return connected_components(graph, directed=False)[1]


def assign_splits(strata, groups):
    strata, groups = np.asarray(strata), np.asarray(groups)
    split = np.full(len(strata), HOLDOUT, dtype=object)

    tenths = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=SEED)
    rest, _ = next(tenths.split(strata, strata, groups))

    folds = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    parts = folds.split(rest, strata[rest], groups[rest])
    for number, (_, members) in enumerate(parts):
        split[rest[members]] = str(number)
    return split


def main():
    rows = read_csv(TRAIN)
    texts = [row["text"] for row in rows]
    langs = detect_languages(texts)
    groups = near_duplicate_groups(texts)
    strata = [f"{row['label']}_{lang}" for row, lang in zip(rows, langs, strict=True)]
    split = assign_splits(strata, groups)

    with SPLITS.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["id", "lang", "group", "split"])
        writer.writerows(
            zip((row["id"] for row in rows), langs, groups, split, strict=True)
        )
    built = {
        "train_sha256": sha256(TRAIN),
        "seed": SEED,
        "folds": FOLDS,
        "similarity": SIMILARITY,
        "splits_sha256": sha256(SPLITS),
    }
    if not META.is_file():
        META.write_text(json.dumps(built, indent=2) + "\n", encoding="utf-8")
    elif built != meta():
        raise SystemExit("These splits differ from the team's: see splits.meta.json")


if __name__ == "__main__":
    main()
