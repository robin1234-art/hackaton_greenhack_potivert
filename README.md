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

Teammates clone the team repository and run `uvx greenaihack@latest login`.

## What's inside

| Path | Purpose |
| --- | --- |
| `my_eval.py` | Inference script run by the evaluation. `RECIPE` chooses the approach it runs. |
| `data/sample.csv` | Ten prompts from the training set with their labels: `id`, `text`, `label` (`0` safe, `1` unsafe) and `label_str` (`safe` or `unsafe`). The hidden test set has the same `id` and `text` columns, without labels. |
| `benchmark/` | Shared evaluation of our approaches, see [Benchmark](#benchmark). |
| `models/` | Model weights. The CLI uploads them when you submit, so don't commit them to Git. |
| `pyproject.toml`, `uv.lock` | Your Python dependencies. Add packages with `uv add`. |
| `.gitignore` | Keeps weights, local outputs, secrets and DVC state out of Git. |
| `AGENTS.md`, `CLAUDE.md` | Instructions for coding agents such as Claude Code, Codex or Copilot. |
| `.dvc/`, `.dvcignore`, `.gitlab-ci.yml` | Used by the submission system. Don't edit them. |

`greenaihack register` adds `greenaihack.json` and the DVC remote settings for your team.

## Run locally

Train the model first (see [Benchmark](#benchmark) for the setup):

```bash
uv run --group bench python -m benchmark.run train benchmark/recipes/tfidf_logreg.py
uv run --locked python my_eval.py
```

The script reads `data/sample.csv` and writes `predictions.json` with one label (`0` or `1`) per row, in the same order. During evaluation it reads the CSV at the path in `GREENAIHACK_TEST_DATA` instead.

## Benchmark

`benchmark/` compares our approaches on the same data splits. Install every dependency once, then download the training set:

```bash
uv sync --all-groups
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


def save(model, directory): ...  # write the trained model into directory (a Path)


def load(config, directory): ...  # return the saved model, ready to predict
```

`cv` and `holdout` also record the false positive rate (safe prompts flagged unsafe) and the false negative rate (unsafe prompts missed).

`cv` calls `build` once per fold, so each fold trains a new model. Each run saves a JSON file in `benchmark/results/<name>/`: commit it to share your score.

- Starting weights must be pretrained ones, never weights already fine-tuned on `train.csv`: the scores would be inflated.
- Load weights in `build` or `fit`, so that the recorded time covers prediction only. Times are only comparable on the same machine.
- Add packages a recipe needs with `uv add <package>`. They go in the main dependencies, so that everyone and the evaluation can run any recipe.

### Fine-tuned encoders

`ft_minilm`, `ft_mmbert_small` and `ft_eurobert_210m` fine-tune a pretrained encoder end to end (`models/finetune.py`). All three use the same training settings, so their results compare the models.

Train them on an NVIDIA GPU: `cv` trains each model five times, and an 8 GB Mac runs out of memory. On the GPU machine, set up the benchmark as above, then:

```bash
for recipe in ft_minilm ft_mmbert_small ft_eurobert_210m; do
  uv run --group bench python -m benchmark.run cv benchmark/recipes/$recipe.py
done
```

`notebooks/kaggle_finetune.ipynb` runs this on a Kaggle GPU, then trains the winner. Once the run has ended, `uv run --group bench python -m benchmark.fetch_kaggle` copies its results into the repository.

The first run downloads the pretrained weights. Before submitting one, `train` it and don't `git add` its `models/ft_*/` folder: the CLI uploads it.

### Holdout

Never train, tune or analyse errors on the holdout rows. `benchmark/data.py` keeps them out of `cv`, but nothing stops you from reading them in `train.csv`: this is a team rule. Score them only for finalists, before a submission:

```bash
uv run --group bench python -m benchmark.run holdout benchmark/recipes/<finalist>.py
```

Tests: `uv run --group bench python -m pytest benchmark/tests`.

## Choose what to submit

Set `RECIPE` in `my_eval.py`, then train and check it:

```bash
uv run --group bench python -m benchmark.run train benchmark/recipes/<recipe>.py
uv run --locked python my_eval.py
```

`train` fits on the same 90 % as `holdout` and saves to `models/<name>/`.

Then rehearse the evaluation:

```bash
uv run --group bench python -m benchmark.run check
```

`check` first runs `my_eval.py` in a fresh environment, to catch a package missing from the main dependencies. It then runs it offline on 11,500 unlabelled prompts and measures the whole script (imports, loading, prediction) with CodeCarbon, using the French electricity mix, and keeps the median of 3 runs. Commit the result file to share it; `leaderboard` lists them.

`leaderboard` also estimates the ranking score, `accuracy × max(0, 1 − CO2 / CO2_ref)`, from the latest `cv` accuracy of the same config and the `check` CO2. The reference is 1 g CO2e (`CO2_REF_GRAMS` in `benchmark/run.py`), deduced from the official leaderboard. The estimate is optimistic: `check` leaves out the embodied impact and runs on another machine.

The numbers compare approaches on one machine. They are not the official ones: the evaluation uses another machine and adds the embodied impact of its hardware.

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

## Submit

Commit your code, then:

```bash
uvx greenaihack@latest submit --model models/<name>
```

See the participant guide for submitting model weights and reading results.
