"""Run a recipe on the ten rows of data/sample.csv, before a full cv.

python models/system-one-model/smoke.py models/system-one-model/<recipe>.py

Checks that the recipe loads, predicts one 0 or 1 per row, and how long it
takes. Ten rows say nothing about accuracy.
"""

import argparse
import sys
import time
from pathlib import Path

# Run as a script, Python only sees this folder: add the repository root.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from benchmark.data import ROOT, read_csv  # noqa: E402
from benchmark.run import load_recipe  # noqa: E402

SAMPLE = ROOT.parent / "data" / "sample.csv"


def main():
    parser = argparse.ArgumentParser(prog="smoke.py")
    parser.add_argument("recipe")
    build, config = load_recipe(parser.parse_args().recipe)
    rows = read_csv(SAMPLE)
    model = build(config)
    start = time.perf_counter()
    predictions = list(model.predict([row["text"] for row in rows]))
    seconds = time.perf_counter() - start
    if len(predictions) != len(rows) or any(p not in (0, 1) for p in predictions):
        raise SystemExit("predict() must return exactly one 0 or 1 per text")
    correct = sum(
        int(row["label"]) == p for row, p in zip(rows, predictions, strict=True)
    )
    print(
        f"ok: {len(rows)} predictions in {seconds:.2f} s, {correct}/{len(rows)} correct"
    )


if __name__ == "__main__":
    main()
