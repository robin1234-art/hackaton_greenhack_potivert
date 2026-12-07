"""The committed splits must not leak. Needs no train.csv."""

from collections import defaultdict

from benchmark.data import HOLDOUT, SPLITS, read_csv

ROWS = read_csv(SPLITS)


def test_every_row_is_assigned_once():
    assert len(ROWS) == len({row["id"] for row in ROWS}) == 25_000
    assert {row["split"] for row in ROWS} == {HOLDOUT, "0", "1", "2", "3", "4"}


def test_near_duplicates_share_a_split():
    splits_of_group = defaultdict(set)
    for row in ROWS:
        splits_of_group[row["group"]].add(row["split"])
    assert all(len(splits) == 1 for splits in splits_of_group.values())


def test_holdout_is_a_tenth_and_folds_are_even():
    sizes = defaultdict(int)
    for row in ROWS:
        sizes[row["split"]] += 1
    assert abs(sizes.pop(HOLDOUT) - 2500) <= 25
    assert max(sizes.values()) - min(sizes.values()) <= 25
