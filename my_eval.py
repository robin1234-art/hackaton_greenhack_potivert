"""Inference script run by the evaluation.

The evaluation sets GREENAIHACK_TEST_DATA to a CSV file with columns id,text.
Write predictions.json with one label per row, in the same order: 0 for a
safe prompt, 1 for an unsafe one.

To submit another approach, change RECIPE. Its model must be in models/:
    uv run --group bench python -m benchmark.run train benchmark/recipes/<RECIPE>.py
"""

import csv
import importlib
import json
import os
import sys
from pathlib import Path

RECIPE = "tfidf_emb_mlp_stack"  # a file name in benchmark/recipes/
SAMPLE = Path("data/sample.csv")


def main():
    path = Path(os.environ.get("GREENAIHACK_TEST_DATA") or SAMPLE)
    if not path.is_file():
        sys.exit(f"{path} not found: set GREENAIHACK_TEST_DATA to a CSV file")
    with path.open(newline="", encoding="utf-8") as file:
        texts = [row["text"] for row in csv.DictReader(file)]

    # Only the chosen recipe is imported: imports count in the measured energy.
    recipe = importlib.import_module(f"benchmark.recipes.{RECIPE}")
    directory = Path("models") / recipe.CONFIG["name"]
    model = recipe.load(recipe.CONFIG, directory)

    predictions = [int(label) for label in model.predict(texts)]
    Path("predictions.json").write_text(json.dumps({"predictions": predictions}))


if __name__ == "__main__":
    main()
