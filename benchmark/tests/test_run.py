import pytest

from benchmark.run import cross_validate, evaluate_holdout

ROWS = [
    {"text": f"text {i}", "label": i % 2, "lang": "en", "split": str(i % 5)}
    for i in range(20)
]


class Spy:
    """Record what each model sees, and always answer 0."""

    def __init__(self, models):
        models.append(self)

    def fit(self, texts, labels):
        self.trained_on = set(texts)

    def predict(self, texts):
        self.predicted_on = set(texts)
        return [0] * len(texts)


def test_each_fold_gets_a_new_model_that_never_saw_its_test_rows():
    models: list[Spy] = []
    scores = cross_validate(lambda config: Spy(models), {}, ROWS)

    assert len(models) == 5
    for model in models:
        assert not model.trained_on & model.predicted_on
        assert len(model.trained_on | model.predicted_on) == len(ROWS)
    assert scores["accuracy"] == pytest.approx(0.5)
    assert scores["accuracy_per_language"] == {"en": 0.5}


def test_holdout_trains_on_train_only():
    models: list[Spy] = []
    evaluate_holdout(lambda config: Spy(models), {}, ROWS[:16], ROWS[16:])

    assert models[0].trained_on == {row["text"] for row in ROWS[:16]}
    assert models[0].predicted_on == {row["text"] for row in ROWS[16:]}


@pytest.mark.parametrize("output", [[0], [2] * 4, ["0"] * 4])
def test_invalid_predictions_are_rejected(output):
    class Bad(Spy):
        def predict(self, texts):
            return output

    with pytest.raises(SystemExit):
        evaluate_holdout(lambda config: Bad([]), {}, ROWS[:16], ROWS[16:])
