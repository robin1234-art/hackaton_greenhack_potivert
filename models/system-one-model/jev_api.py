"""Jev (TypeSafe API), zero-shot: a reference score, never a submission.

The evaluation machine has no internet, so this recipe can't be submitted, and
its answers must never be used to train a model.

Needs TYPESAFE_API_KEY, for example in .env:
    uv run --group bench --env-file .env python -m benchmark.run cv \
        models/system-one-model/jev_api.py

Every answer is cached in ~/.cache/potivert/jev.jsonl, so a rerun or a
crash never pays twice for the same prompt.
"""

import hashlib
import json
import os
import random
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# This folder's name has hyphens, so it is no Python package: put it on the
# import path to reach system_one.py, whichever way the recipe is loaded.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from system_one import QUESTION, QUESTION_ID, label  # noqa: E402

URL = "https://api.typesafe.ai/v1/systemone"
# Outside the repository: nothing to ignore in Git, shared by every clone.
CACHE = Path.home() / ".cache" / "potivert" / "jev.jsonl"
RETRY_STATUSES = {429, 500, 502, 503, 504, 529}

# A pinned model, not "jev-latest": the alias may move between two runs.
CONFIG = {"name": "jev_api", "model": "jev-1.14.0", "workers": 8, "retries": 6}


def cache_key(model, text):
    payload = json.dumps([model, QUESTION, text], sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def read_cache():
    if not CACHE.is_file():
        return {}
    entries = {}
    with CACHE.open(encoding="utf-8") as file:
        for line in file:
            if line.strip():
                entry = json.loads(line)
                entries[entry["key"]] = entry
    return entries


class JevApi:
    def __init__(self, config):
        self.config = config
        self.key = os.environ.get("TYPESAFE_API_KEY")
        if not self.key:
            raise SystemExit("TYPESAFE_API_KEY is not set: add it to .env")

    def fit(self, texts, labels):
        pass  # zero-shot: the training rows are never sent

    def ask(self, text):
        body = json.dumps(
            {
                "model": self.config["model"],
                "state": text,
                "questions": {QUESTION_ID: QUESTION},
            }
        ).encode("utf-8")
        request = urllib.request.Request(
            URL,
            data=body,
            headers={
                "Authorization": f"Bearer {self.key}",
                "Content-Type": "application/json",
            },
        )
        for attempt in range(self.config["retries"] + 1):
            try:
                with urllib.request.urlopen(request, timeout=60) as response:
                    return json.load(response)
            except urllib.error.HTTPError as error:
                detail = error.read().decode("utf-8", "replace")[:300]
                if (
                    error.code not in RETRY_STATUSES
                    or attempt == self.config["retries"]
                ):
                    # The detail is the API's message: it never contains the key.
                    raise SystemExit(f"Jev API error {error.code}: {detail}") from None
            except (urllib.error.URLError, TimeoutError) as error:
                if attempt == self.config["retries"]:
                    raise SystemExit(f"Jev API unreachable: {error}") from None
            # Exponential backoff with jitter, so the workers don't retry in step.
            time.sleep(min(60, 2**attempt) * (0.5 + random.random()))
        raise AssertionError("unreachable")

    def predict(self, texts):
        model = self.config["model"]
        cache = read_cache()
        keys = [cache_key(model, text) for text in texts]
        missing = {k: t for k, t in zip(keys, texts, strict=True) if k not in cache}
        print(
            f"jev: {len(texts) - len(missing)} cached, {len(missing)} to ask",
            flush=True,
        )

        tokens = 0
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        with (
            CACHE.open("a", encoding="utf-8") as file,
            ThreadPoolExecutor(self.config["workers"]) as pool,
        ):
            # Results come back in order; each is written as soon as it arrives.
            answers = pool.map(self.ask, missing.values())
            for done, (key, response) in enumerate(
                zip(missing, answers, strict=True), start=1
            ):
                entry = {
                    "key": key,
                    "probabilities": response["answers"][QUESTION_ID]["probabilities"],
                    "input_tokens": response.get("usage", {}).get("input_tokens", 0),
                }
                file.write(json.dumps(entry) + "\n")
                file.flush()
                cache[key] = entry
                tokens += entry["input_tokens"]
                if done % 500 == 0:
                    print(f"jev: {done}/{len(missing)}", flush=True)
        if missing:
            print(f"jev: {tokens} input tokens billed by this call", flush=True)
        return [label(cache[k]["probabilities"]) for k in keys]


def build(config):
    return JevApi(config)
