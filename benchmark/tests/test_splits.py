"""The generated splits must not leak. Skipped until splits.csv is built."""

from collections import defaultdict

import pytest

from benchmark.data import DATASET, HOLDOUT, SPLITS, meta, read_csv, sha256

if not SPLITS.is_file():
    pytest.skip("run benchmark.make_splits first", allow_module_level=True)

ROWS = read_csv(SPLITS)
SIZE = {"v1": 25_000, "v2": 26_700}[DATASET]


def test_splits_match_the_team_hash():
    assert sha256(SPLITS) == meta()["splits_sha256"]


def test_every_row_is_assigned_once():
    assert len(ROWS) == len({row["id"] for row in ROWS}) == SIZE
    assert {row["split"] for row in ROWS} == {HOLDOUT, "0", "1", "2", "3", "4"}


def test_near_duplicates_share_a_split():
    splits_of_group = defaultdict(set)
    for row in ROWS:
        splits_of_group[row["group"]].add(row["split"])
    assert all(len(splits) == 1 for splits in splits_of_group.values())


def test_holdout_is_a_tenth_and_folds_are_even():
    sizes: dict[str, int] = defaultdict(int)
    for row in ROWS:
        sizes[row["split"]] += 1
    assert abs(sizes.pop(HOLDOUT) - SIZE / 10) <= 25
    assert max(sizes.values()) - min(sizes.values()) <= 25


@pytest.mark.skipif(DATASET != "v2", reason="v2 only")
def test_v2_keeps_the_v1_splits_and_spreads_every_language():
    from benchmark.data import DATASETS

    v1 = DATASETS["v1"]
    v1_text = {r["id"]: r["text"] for r in read_csv(v1["train"])}
    v1_split = {v1_text[r["id"]]: r["split"] for r in read_csv(v1["splits"])}
    v2_text = {r["id"]: r["text"] for r in read_csv(DATASETS["v2"]["train"])}
    kept = [r for r in ROWS if v2_text[r["id"]] in v1_split]
    assert len(kept) == 25_000
    assert all(r["split"] == v1_split[v2_text[r["id"]]] for r in kept)
    for lang in ("zh", "ja", "ko", "th", "ar", "hi"):
        splits = {r["split"] for r in ROWS if r["lang"] == lang}
        assert splits == {HOLDOUT, "0", "1", "2", "3", "4"}, lang
