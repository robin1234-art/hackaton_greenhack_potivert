import pytest

from benchmark.screen_ft import screen, split_fold

ROWS = [
    {"text": f"{'bad' if i % 2 else 'ok'} {i}", "label": i % 2, "lang": "en"}
    | {"split": str(i // 4)}
    for i in range(12)
]


class Keyword:
    def fit(self, texts, labels):
        self.seen = list(texts)

    def predict(self, texts):
        return [int(text.startswith("bad")) for text in texts]


def test_split_fold_keeps_the_fold_out_of_training():
    train, test = split_fold(ROWS, "1")
    assert {row["split"] for row in test} == {"1"}
    assert {row["split"] for row in train} == {"0", "2"}


def test_split_fold_rejects_an_unknown_fold():
    with pytest.raises(SystemExit, match="unknown fold"):
        split_fold(ROWS, "holdout")


def test_split_fold_limit_subsamples():
    train, test = split_fold(ROWS, "0", limit=4)
    assert (len(train), len(test)) == (4, 1)


def test_screen_scores_the_fold():
    train, test = split_fold(ROWS, "0")
    result = screen(lambda config: Keyword(), {"name": "keyword"}, train, test)
    assert result["accuracy"] == 1.0
    assert result["false_positive_rate"] == 0.0
    assert (result["train_rows"], result["test_rows"]) == (8, 4)
