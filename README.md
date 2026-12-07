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
| `my_eval.py` | Inference script run by the evaluation. Replace `predict()` with your model. |
| `data/sample.csv` | Ten prompts from the training set with their labels: `id`, `text`, `label` (`0` safe, `1` unsafe) and `label_str` (`safe` or `unsafe`). The hidden test set has the same `id` and `text` columns, without labels. |
| `models/` | Model weights. The CLI uploads them when you submit, so don't commit them to Git. |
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
uvx greenaihack@latest submit
```

See the participant guide for submitting model weights and reading results.
