"""Share the team's model weights through private Hugging Face repos.

Weights live in `models/<name>/` and never go through Git. This script copies
them to and from private repos in the team's Hugging Face organization, so
every teammate gets the same files. It only runs on our machines: the
evaluation has no internet and loads everything from `models/`.

    uv run --group hub hf auth login                  # once per machine
    uv run --group hub python scripts/load_models.py pull            # all models
    uv run --group hub python scripts/load_models.py pull mmbert-safety
    uv run --group hub python scripts/load_models.py push mmbert-safety

After a push, put the printed commit in MODELS[...]["revision"] and commit this
file, so teammates download exactly that version.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import TypedDict

from huggingface_hub import HfApi, snapshot_download
from huggingface_hub.errors import HfHubHTTPError

# Hugging Face organization that owns the private repos. Every teammate must be
# a member of it to download.
HF_NAMESPACE = "Potivert"

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

# Local noise, and the .gitattributes the Hub adds to every repo: never weights.
IGNORE_PATTERNS = ["__pycache__/*", "*.pyc", ".DS_Store", ".gitkeep", ".gitattributes"]


class ModelEntry(TypedDict):
    repo: str  # repo name inside HF_NAMESPACE
    revision: str | None  # commit to download; None means the latest on main


# Folder under models/ -> its Hugging Face repo.
MODELS: dict[str, ModelEntry] = {
    "mmbert-base": {
        "repo": "mmbert-base",
        "revision": "a6019cd779a4788245625c408731732e3cca37e5",
    },
    "mmbert-safety": {
        "repo": "mmbert-safety",
        "revision": "be7a4a0b9ab0d05cd73640129618ff156eefc213",
    },
    "laya-multilingual": {
        "repo": "laya-multilingual",
        "revision": "5fcd9e96bb97f5830f54e8499b36046172505489",
    },
}


def repo_id(name: str) -> str:
    return f"{HF_NAMESPACE}/{MODELS[name]['repo']}"


def pull(name: str) -> None:
    entry = MODELS[name]
    target = MODELS_DIR / name
    print(f"pull {repo_id(name)}@{entry['revision'] or 'main'} -> models/{name}")
    snapshot_download(
        repo_id=repo_id(name),
        revision=entry["revision"],
        local_dir=target,
        ignore_patterns=IGNORE_PATTERNS,
    )


def push(name: str, message: str) -> None:
    source = MODELS_DIR / name
    if not source.is_dir():
        sys.exit(f"models/{name} does not exist: nothing to push")
    api = HfApi()
    # private=True only applies on creation; an existing repo keeps its setting.
    api.create_repo(repo_id(name), repo_type="model", private=True, exist_ok=True)
    print(f"push models/{name} -> {repo_id(name)}")
    commit = api.upload_folder(
        repo_id=repo_id(name),
        folder_path=source,
        commit_message=message,
        ignore_patterns=IGNORE_PATTERNS,
    )
    print(f'done: set MODELS["{name}"]["revision"] = "{commit.oid}" to pin it')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    pull_cmd = sub.add_parser("pull", help="download models into models/")
    pull_cmd.add_argument("names", nargs="*", help="default: every model")
    push_cmd = sub.add_parser("push", help="upload models/<name> to its repo")
    push_cmd.add_argument("names", nargs="+")
    push_cmd.add_argument("-m", "--message", default="Update weights")
    args = parser.parse_args()

    names: list[str] = args.names or list(MODELS)
    unknown = [n for n in names if n not in MODELS]
    if unknown:
        parser.error(f"unknown model(s) {unknown}; known: {list(MODELS)}")
    try:
        for name in names:
            if args.command == "pull":
                pull(name)
            else:
                push(name, args.message)
    except HfHubHTTPError as err:
        # 401/403/404 on a private repo usually means: not logged in, or not a
        # member of the organization.
        sys.exit(
            f"Hugging Face refused the request: {err}\n"
            f"Check `hf auth whoami` and your membership of {HF_NAMESPACE}."
        )


if __name__ == "__main__":
    main()
