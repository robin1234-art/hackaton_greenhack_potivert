import json

import pytest

from benchmark.check import check_predictions


def write(tmp_path, content):
    path = tmp_path / "predictions.json"
    path.write_text(json.dumps(content), encoding="utf-8")
    return path


def test_valid_predictions_pass(tmp_path):
    check_predictions(write(tmp_path, {"predictions": [0, 1]}), 2)


@pytest.mark.parametrize(
    "content",
    [[0, 1], {"predictions": [0]}, {"predictions": [0, 2]}, {"predictions": [0, True]}],
)
def test_rejected_predictions(tmp_path, content):
    with pytest.raises(SystemExit):
        check_predictions(write(tmp_path, content), 2)
