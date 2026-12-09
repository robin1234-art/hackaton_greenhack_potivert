"""Machine-translate training prompts into another language, labels unchanged.

    uv run --group bench python -m notebooks.translate en fr --limit 2000

Allowed by the organizers on 2026-12-07: the provided training set, translated
with a general-purpose pretrained model (Helsinki-NLP opus-mt). Only CV rows
are translated, never the holdout. Each translation keeps the id of its source
prompt, so it inherits the source's fold: train on it only when the source is
in the training folds.

Writes ~/.cache/potivert/translations/<src>-<tgt>.csv (id, text), or under
$POTIVERT_TRANSLATIONS, and appends
to it: rerunning with a larger --limit translates only the missing prompts.
Prompts are translated line by line; a line longer than 512 tokens is cut.
"""

import argparse
import csv
import os
import random
import time
from pathlib import Path

from benchmark.data import load_rows

# POTIVERT_TRANSLATIONS moves it, e.g. to /kaggle/working/translations.
CACHE = Path(
    os.environ.get("POTIVERT_TRANSLATIONS")
    or Path.home() / ".cache" / "potivert" / "translations"
)


def pick_device():
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# Targets without their own opus-mt-en-<tgt> model, or whose model serves
# several scripts: the model, then target tokens to try, first match wins.
MODELS = {
    ("en", "zh"): ("Helsinki-NLP/opus-mt-en-zh", [">>cmn_Hans<<", ">>cmn<<"]),
    ("en", "ja"): ("Helsinki-NLP/opus-tatoeba-en-ja", []),
    # opus-mt-tc-big-en-ko emits gibberish with our transformers: use M2M100.
    ("en", "ko"): ("facebook/m2m100_418M", []),
    ("en", "th"): ("Helsinki-NLP/opus-mt-en-mul", [">>tha<<"]),
    ("en", "ar"): ("Helsinki-NLP/opus-mt-en-ar", [">>ara<<", ">>arb<<"]),
}


def path_for(src, tgt, v2=False):
    return CACHE / f"{'v2-' if v2 else ''}{src}-{tgt}.csv"


def read_translations(src, tgt, v2=False):
    path = path_for(src, tgt, v2)
    if not path.is_file():
        return {}
    with path.open(newline="", encoding="utf-8") as file:
        return {row["id"]: row["text"] for row in csv.DictReader(file)}


class Translator:
    def __init__(self, src, tgt, batch_size, fp16=False):
        from transformers import (
            M2M100ForConditionalGeneration,
            M2M100Tokenizer,
            MarianMTModel,
            MarianTokenizer,
        )

        name, tokens = MODELS.get((src, tgt), (f"Helsinki-NLP/opus-mt-{src}-{tgt}", []))
        self.device = pick_device()
        self.generate_args = {}
        if "m2m100" in name:  # the target language is forced as first token
            self.tokenizer = M2M100Tokenizer.from_pretrained(name, src_lang=src)
            model_class = M2M100ForConditionalGeneration
            self.generate_args["forced_bos_token_id"] = self.tokenizer.get_lang_id(tgt)
            self.generate_args["no_repeat_ngram_size"] = 4  # it loops otherwise
        else:
            self.tokenizer = MarianTokenizer.from_pretrained(name)
            model_class = MarianMTModel
        vocab = self.tokenizer.get_vocab()
        known = [token for token in tokens if token in vocab]
        if tokens and not known:
            offered = sorted(t for t in vocab if t.startswith(">>"))
            raise SystemExit(f"{name}: none of {tokens} in {offered[:40]}")
        self.prefix = f"{known[0]} " if known else ""
        print(f"{name} {self.prefix}", flush=True)
        self.model = model_class.from_pretrained(name).to(self.device).eval()
        if fp16 or self.device == "cuda":
            self.model.half()  # faster on a GPU
        self.batch_size = batch_size

    def lines(self, lines):
        import torch

        order = sorted(range(len(lines)), key=lambda i: len(lines[i]))
        out = [""] * len(lines)
        for start in range(0, len(order), self.batch_size):
            idx = order[start : start + self.batch_size]
            batch = self.tokenizer(
                [self.prefix + lines[i] for i in idx],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512,
            ).to(self.device)
            with torch.no_grad():
                generated = self.model.generate(
                    **batch, num_beams=1, max_length=512, **self.generate_args
                )
            for i, text in zip(
                idx,
                self.tokenizer.batch_decode(generated, skip_special_tokens=True),
                strict=True,
            ):
                out[i] = text
        return out

    def prompts(self, texts):
        """Translate each non-empty line, keep the line breaks."""
        split = [text.split("\n") for text in texts]
        flat = [line for lines in split for line in lines if line.strip()]
        translated = iter(self.lines(flat))
        return [
            "\n".join(next(translated) if line.strip() else line for line in lines)
            for lines in split
        ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("src")
    parser.add_argument("tgt")
    parser.add_argument("--limit", type=int, help="random sample of source prompts")
    parser.add_argument("--chunk", type=int, default=500, help="prompts per write")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--fp16", action="store_true", help="also on mps or cpu")
    parser.add_argument("--v2", action="store_true", help="sources and ids from v2")
    args = parser.parse_args()

    if args.v2:  # v2 has no holdout: train_v2 keeps translations in their fold
        from notebooks.train_v2 import load_v2

        texts, labels, langs = load_v2()
        rows = [
            {"id": str(i), "text": text}
            for i, (text, lang) in enumerate(zip(texts, langs, strict=True))
            if lang == args.src
        ]
    else:
        cv, _ = load_rows()  # the holdout stays unread
        rows = [row for row in cv if row["lang"] == args.src]
    random.Random(0).shuffle(rows)  # the same order for every limit
    if args.limit:
        rows = rows[: args.limit]
    done = read_translations(args.src, args.tgt, args.v2)
    todo = [row for row in rows if row["id"] not in done]
    print(f"{args.src}->{args.tgt}: {len(rows)} prompts, {len(todo)} to translate")
    if not todo:
        return

    translator = Translator(args.src, args.tgt, args.batch_size, args.fp16)
    path = path_for(args.src, args.tgt, args.v2)
    path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not path.is_file()
    start = time.perf_counter()
    with path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        if new_file:
            writer.writerow(["id", "text"])
        for first in range(0, len(todo), args.chunk):
            chunk = todo[first : first + args.chunk]
            texts = translator.prompts([row["text"] for row in chunk])
            writer.writerows(
                (row["id"], text) for row, text in zip(chunk, texts, strict=True)
            )
            file.flush()
            done_now = first + len(chunk)
            rate = done_now / (time.perf_counter() - start)
            print(f"{done_now}/{len(todo)} prompts, {rate:.1f}/s", flush=True)


if __name__ == "__main__":
    main()
