"""Build splits.csv: 10 % holdout, then 5 folds on the remaining 90 %.

Run once per clone, and once more with BENCH_DATASET=v2 for splits_v2.csv.
The result must match the hash in the meta file: other splits would make
results incomparable. To change them on purpose, delete the meta file first.

Both cuts are stratified on label x language, and near-duplicate texts always
land on the same side.

v2 contains every v1 prompt, renumbered. Those keep their v1 language, group
and split (matched on the text), so v1 and v2 results share the same rows; only
the prompts new in v2 are split, among themselves.
"""

import csv
import json

import numpy as np
from py3langid.langid import MODEL_FILE, LanguageIdentifier
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold

from benchmark.data import (
    DATASET,
    DATASETS,
    HOLDOUT,
    LANGUAGES,
    META,
    SPLITS,
    TRAIN,
    meta,
    read_csv,
    sha256,
)
from benchmark.synth.common import script_language

SEED = 42
FOLDS = 5
SIMILARITY = 0.7  # cosine similarity of character n-gram TF-IDF vectors


def detect_languages(texts, languages=LANGUAGES):
    identifier = LanguageIdentifier.from_model_file(MODEL_FILE)
    identifier.set_languages(languages)
    return [identifier.classify(text)[0] for text in texts]


def detect_new_languages(texts):
    """v2 prompts: the script decides (prompts mixing Latin text with a v2
    script count as that v2 language), langid only for Latin-only texts."""
    return [script_language(text) or detect_languages([text])[0] for text in texts]


def near_duplicate_groups(texts, analyzer="char_wb", ngrams=(5, 5)):
    """Give the same group number to texts linked by a chain of similar pairs."""
    vectorizer = TfidfVectorizer(
        analyzer=analyzer, ngram_range=ngrams, min_df=2, dtype=np.float32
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


def write_splits(ids, langs, groups, split):
    with SPLITS.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["id", "lang", "group", "split"])
        writer.writerows(zip(ids, langs, groups, split, strict=True))


def check_meta(built):
    if not META.is_file():
        META.write_text(json.dumps(built, indent=2) + "\n", encoding="utf-8")
    elif built != meta():
        raise SystemExit(f"These splits differ from the team's: see {META.name}")


def main_v2():
    v1 = DATASETS["v1"]
    if (
        not v1["splits"].is_file()
        or sha256(v1["splits"])
        != json.loads(v1["meta"].read_text(encoding="utf-8"))["splits_sha256"]
    ):
        raise SystemExit("Build the v1 splits first: python -m benchmark.make_splits")
    v1_text = {row["id"]: row["text"] for row in read_csv(v1["train"])}
    v1_split = {v1_text[row["id"]]: row for row in read_csv(v1["splits"])}

    rows = read_csv(TRAIN)
    new = [i for i, row in enumerate(rows) if row["text"] not in v1_split]
    langs, groups, split = [None] * len(rows), [None] * len(rows), [None] * len(rows)
    for i, row in enumerate(rows):
        if row["text"] in v1_split:
            old = v1_split[row["text"]]
            langs[i], groups[i], split[i] = old["lang"], int(old["group"]), old["split"]
    offset = max(g for g in groups if g is not None) + 1

    texts = [rows[i]["text"] for i in new]
    new_langs = detect_new_languages(texts)
    # Chinese, Japanese and Thai have no spaces: plain character 3-grams.
    new_groups = near_duplicate_groups(texts, analyzer="char", ngrams=(3, 3)) + offset
    strata = [
        f"{rows[i]['label']}_{lang}" for i, lang in zip(new, new_langs, strict=True)
    ]
    new_split = assign_splits(strata, new_groups)
    for k, i in enumerate(new):
        langs[i], groups[i], split[i] = new_langs[k], int(new_groups[k]), new_split[k]

    write_splits([row["id"] for row in rows], langs, groups, split)
    check_meta(
        {
            "train_sha256": sha256(TRAIN),
            "v1_splits_sha256": sha256(v1["splits"]),
            "seed": SEED,
            "folds": FOLDS,
            "similarity": SIMILARITY,
            "splits_sha256": sha256(SPLITS),
        }
    )


def main():
    if DATASET == "v2":
        return main_v2()
    rows = read_csv(TRAIN)
    texts = [row["text"] for row in rows]
    langs = detect_languages(texts)
    groups = near_duplicate_groups(texts)
    strata = [f"{row['label']}_{lang}" for row, lang in zip(rows, langs, strict=True)]
    split = assign_splits(strata, groups)

    write_splits([row["id"] for row in rows], langs, groups, split)
    check_meta(
        {
            "train_sha256": sha256(TRAIN),
            "seed": SEED,
            "folds": FOLDS,
            "similarity": SIMILARITY,
            "splits_sha256": sha256(SPLITS),
        }
    )


if __name__ == "__main__":
    main()
