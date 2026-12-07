"""Fetch the results of a Kaggle run of notebooks/kaggle_finetune.ipynb.

python -m benchmark.fetch_kaggle                  # your potivert-finetune notebook
python -m benchmark.fetch_kaggle owner/notebook
python -m benchmark.fetch_kaggle --status         # only say where the run is

Log in once with `uvx --with six kaggle@latest auth login`. Only result files
(benchmark/results/) and fine-tuned models (models/ft_*/) are extracted, and
existing files are never overwritten.
"""

import argparse
import re
import subprocess
import tempfile
import zipfile
from pathlib import Path

from benchmark.data import ROOT

REPO = ROOT.parent
KAGGLE = ["uvx", "--with", "six", "kaggle@latest"]  # the CLI forgets to require six
NOTEBOOK = "potivert-finetune"
ARCHIVES = r".*(results|ft_[A-Za-z0-9_]+)\.zip$"  # written by the notebook
PART = r"[A-Za-z0-9_][A-Za-z0-9_.-]*"  # a file or folder name, never ".."
ALLOWED = re.compile(
    rf"benchmark/results/{PART}/{PART}\.json|models/ft_[A-Za-z0-9_]+/{PART}"
)


def kaggle(*args):
    done = subprocess.run([*KAGGLE, *args], capture_output=True, text=True, check=False)
    if done.returncode:
        command = " ".join(args[:2])
        raise SystemExit(f"kaggle {command} failed:\n{done.stderr or done.stdout}")
    return done.stdout


def default_notebook():
    found = re.search(r"username: (\S+)", kaggle("config", "view"))
    if not found or found[1] == "None":
        raise SystemExit("Not logged in to Kaggle: see this script's docstring")
    return f"{found[1]}/{NOTEBOOK}"


def run_status(notebook):
    output = kaggle("kernels", "status", notebook)
    found = re.search(r"KernelWorkerStatus\.(\w+)", output)
    return found[1] if found else output.strip()


def extract(archive, destination):
    """Write the allowed files of a zip that don't exist yet; return their names."""
    added = []
    with zipfile.ZipFile(archive) as zipped:
        for name in zipped.namelist():
            target = Path(destination) / name
            if not ALLOWED.fullmatch(name) or target.exists():
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(zipped.read(name))
            added.append(name)
    return added


def main():
    parser = argparse.ArgumentParser(prog="python -m benchmark.fetch_kaggle")
    parser.add_argument("notebook", nargs="?", help="owner/notebook on Kaggle")
    parser.add_argument("--status", action="store_true", help="don't download")
    args = parser.parse_args()

    notebook = args.notebook or default_notebook()
    status = run_status(notebook)
    print(f"{notebook}: {status}")
    if args.status:
        return
    if status in ("QUEUED", "RUNNING"):
        raise SystemExit("Not finished: the output can only be downloaded afterwards")

    with tempfile.TemporaryDirectory() as folder:
        # Page size: the output lists the whole working folder, 20 files by default
        kaggle(
            *("kernels", "output", notebook, "-p", folder),
            *("--file-pattern", ARCHIVES, "--page-size", "200"),
        )
        archives = sorted(Path(folder).rglob("*.zip"))
        if not archives:
            raise SystemExit(
                f"No results in the output: read `kaggle kernels logs {notebook}`"
            )
        added = [name for archive in archives for name in extract(archive, REPO)]

    if not added:
        print("Nothing new.")
        return
    for name in added:
        print(f"added {name}")
    print("Compare with: uv run --group bench python -m benchmark.run leaderboard")


if __name__ == "__main__":
    main()
