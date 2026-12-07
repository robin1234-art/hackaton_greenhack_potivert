# LLM safety: team template

Starter repository for the Green AI Hack LLM safety challenge. Your team classifies prompts sent to an LLM as safe (`0`) or unsafe (`1`). Prompts are in English, German, Spanish, French, Italian or Dutch.

## Data

The training set has 25,000 labelled prompts, half safe and half unsafe:
<https://greenaihack-datasets.s3.fr-par.scw.cloud/llm-safety/v1/train.csv>.
It has the same columns as `data/sample.csv`, and texts can span several lines. Split it yourself for validation, and don't commit it: keep it under `data/` locally (`data/train.csv` is ignored). The hidden test set has 11,500 prompts, also half safe and half unsafe. Submissions are scored on accuracy and on the environmental impact of their inference.

The participant guide is at <https://docs.greenaihack.org>.

## Start your team

The captain does this once:

1. Click **Use this template** → **Create a new repository**. Choose your account or organization, make it **private**, and add your teammates.
2. Clone it and register your team from inside it:

   ```bash
   git clone <your-repository-url>
   cd <your-repository>
   uvx greenaihack@latest register
   ```

3. Accept the offer to commit and push the setup files.

Each teammate does this once per machine:

1. Clone the team repository and run `uvx greenaihack@latest login`.
2. Download the models: see [Share model weights](#share-model-weights).

## What's inside

| Path | Purpose |
| --- | --- |
| `my_eval.py` | Inference script run by the evaluation. Replace `predict()` with your model. |
| `data/sample.csv` | Ten prompts from the training set with their labels: `id`, `text`, `label` (`0` safe, `1` unsafe) and `label_str` (`safe` or `unsafe`). The hidden test set has the same `id` and `text` columns, without labels. |
| `benchmark/` | Shared evaluation of our approaches, see [Benchmark](#benchmark). |
| `models/` | Model weights. The CLI uploads them when you submit, so don't commit them to Git. See [Share model weights](#share-model-weights). |
| `scripts/load_models.py` | Downloads and uploads the team's weights through private Hugging Face repos. |
| `pyproject.toml`, `uv.lock` | Your Python dependencies. Add packages with `uv add`. |
| `.gitignore` | Keeps weights, local outputs, secrets and DVC state out of Git. |
| `AGENTS.md`, `CLAUDE.md` | Instructions for coding agents such as Claude Code, Codex or Copilot. |
| `.dvc/`, `.dvcignore`, `.gitlab-ci.yml` | Used by the submission system. Don't edit them. |

`greenaihack register` adds `greenaihack.json` and the DVC remote settings for your team.

## Run locally

```bash
uv run --locked python my_eval.py
```

The script reads `data/sample.csv` and writes `predictions.json` with one label (`0` or `1`) per row, in the same order. During evaluation it reads the CSV at the path in `GREENAIHACK_TEST_DATA` instead.

## Benchmark

`benchmark/` compares our approaches on the same data splits. Install it once, then download the training set:

```bash
uv sync --group bench
curl -o data/train.csv https://greenaihack-datasets.s3.fr-par.scw.cloud/llm-safety/v1/train.csv
uv run --group bench python -m benchmark.make_splits
```

```bash
uv run --group bench python -m benchmark.run cv benchmark/recipes/tfidf_logreg.py
uv run --group bench python -m benchmark.run leaderboard
```

`benchmark/splits.csv` sets 10 % of the training set aside (holdout) and cuts the other 90 % into 5 folds (seed 42). Both cuts are stratified on label and detected language, and near-duplicate prompts stay together. The file is not in Git: `make_splits` rebuilds it and fails if the result differs from the team's, whose hash is in `benchmark/splits.meta.json`.

### Add a recipe

Create a file in `benchmark/recipes/` with a `CONFIG` dict and a `build(config)` function:

```python
CONFIG = {"name": "my_model"}  # also the name of its results folder


def build(config):
    return MyModel(config)  # has fit(texts, labels) and predict(texts) -> 0s and 1s
```

`cv` calls `build` once per fold, so each fold trains a new model. Each run saves a JSON file in `benchmark/results/<name>/`: commit it to share your score.

- Starting weights must be pretrained ones, never weights already fine-tuned on `train.csv`: the scores would be inflated.
- Load weights in `build` or `fit`, so that the recorded time covers prediction only. Times are only comparable on the same machine.
- Add packages a recipe needs with `uv add --group bench <package>`. Packages that `my_eval.py` needs go in the main dependencies (`uv add <package>`).

### Holdout

Never train, tune or analyse errors on the holdout rows. `benchmark/data.py` keeps them out of `cv`, but nothing stops you from reading them in `train.csv`: this is a team rule. Score them only for finalists, before a submission:

```bash
uv run --group bench python -m benchmark.run holdout benchmark/recipes/<finalist>.py
```

Tests: `uv run --group bench python -m pytest benchmark/tests`.

## Lint and type-check

```bash
uv run --group lint ruff check
uv run --group lint ruff format --check
uv run --group lint --group bench mypy
```

`ruff check --fix` and `ruff format` apply the fixes. mypy needs the `bench` group to see the libraries the code imports.

To run all three before each commit, install the Git hook once per clone:

```bash
uv run --group lint pre-commit install --allow-missing-config
```

The hook applies ruff's fixes and then stops the commit: review them, `git add` them and commit again. `--allow-missing-config` keeps commits working on branches that don't have the hook configuration yet.

## Share model weights

Weights live in private repos of the [Potivert](https://huggingface.co/Potivert) Hugging Face organization, not in Git. Ask to be invited, create a token at <https://huggingface.co/settings/tokens> (Read to download, Write to upload), then:

```bash
uv run --group hub hf auth login                       # once per machine; the token stays out of the repo
uv run --group hub python scripts/load_models.py pull  # all models, or: pull mmbert-safety
```

To share a model: add it to `MODELS` in `scripts/load_models.py`, run `push <name> -m "..."`, put the printed commit in its `revision`, and commit.

Don't add `models/` to `.gitignore`: the submission would run without your models.

## Submit

Commit your code, then:

```bash
uvx greenaihack@latest submit
```

See the participant guide for submitting model weights and reading results.
