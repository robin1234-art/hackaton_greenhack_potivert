"""Rehearse the evaluation: run my_eval.py as the server does and measure it."""

import csv
import json
import os
import random
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

from benchmark.data import ROOT, SAMPLE

REPOSITORY = ROOT.parent
PREDICTIONS = REPOSITORY / "predictions.json"
TEST_ROWS = 11_500  # size of the hidden test set
MAX_BYTES = 5_000_000
REPEATS = 3  # one measure alone can be off by a factor of 2


def check_predictions(path, expected):
    """Stop if the file would be rejected. Never print its content."""
    if not path.is_file():
        raise SystemExit("my_eval.py did not write predictions.json")
    if path.stat().st_size > MAX_BYTES:
        raise SystemExit("predictions.json is larger than 5 MB")
    content = json.loads(path.read_text(encoding="utf-8"))
    predictions = content.get("predictions") if isinstance(content, dict) else None
    if not isinstance(predictions, list) or len(predictions) != expected:
        raise SystemExit(f'predictions.json needs {expected} "predictions"')
    if any(type(p) is not int or p not in (0, 1) for p in predictions):
        raise SystemExit("every prediction must be 0 or 1")


def run_eval(command, data, rows):
    PREDICTIONS.unlink(missing_ok=True)  # a previous run's file must not pass
    environment = {
        **os.environ,
        "GREENAIHACK_TEST_DATA": str(data),
        "HF_HUB_OFFLINE": "1",
    }
    done = subprocess.run(command, cwd=REPOSITORY, env=environment, check=False)
    if done.returncode:
        raise SystemExit("my_eval.py failed")
    check_predictions(PREDICTIONS, rows)


def check_submission(rows):
    """Return the median duration, energy and CO2 of a run of my_eval.py."""
    from codecarbon import OfflineEmissionsTracker

    print("dependencies: running on the sample in a fresh environment", flush=True)
    with SAMPLE.open(newline="", encoding="utf-8") as file:
        sample_rows = len(list(csv.DictReader(file)))
    run_eval(
        ["uv", "run", "--locked", "--isolated", "python", "my_eval.py"],
        SAMPLE,
        sample_rows,
    )

    rows = random.Random(42).sample(rows, min(TEST_ROWS, len(rows)))
    print(f"measure: running on {len(rows)} prompts", flush=True)
    with tempfile.TemporaryDirectory() as directory:
        data = Path(directory) / "test.csv"
        with data.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, ["id", "text"], extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)  # id and text only, like the hidden test set

        runs = []
        for _ in range(REPEATS):
            # Offline: no geolocation request, and the French mix like the evaluation.
            tracker = OfflineEmissionsTracker(
                country_iso_code="FRA",
                output_methods=[],  # run.py saves the result
                log_level="error",
                allow_multiple_runs=True,
            )
            tracker.start()
            try:
                run_eval([sys.executable, "my_eval.py"], data, len(rows))
            finally:
                tracker.stop()
            runs.append(tracker.final_emissions_data)
    PREDICTIONS.unlink()

    return {
        "rows": len(rows),
        "repeats": REPEATS,
        "total_seconds": statistics.median(run.duration for run in runs),
        "energy_wh": 1000 * statistics.median(run.energy_consumed for run in runs),
        "co2_grams": 1000 * statistics.median(run.emissions for run in runs),
    }
