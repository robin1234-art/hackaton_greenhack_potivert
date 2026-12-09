"""Surface variants the test may contain and the training set lacks (CPU).

    BENCH_DATASET=v2 python -m benchmark.synth.variants data/synth/nllb_v1.kept.csv

- romanized Hindi and Arabic (Latin transliteration, as typed on many phones);
- traditional Chinese (the translations and most real prompts are simplified).

Sources: the real prompts in those languages and the given synthetic files
(already filtered). A variant keeps the source_id of the real prompt.
"""

import argparse
import random

from benchmark.data import SYNTH, load_rows
from benchmark.synth.common import read_rows, write_rows

SHARE = {"hi": 0.5, "ar": 0.3, "zh": 0.3}  # share of the prompts given a variant


def romanize(text):
    from unidecode import unidecode

    return unidecode(text)


def traditional(text, converter=[]):  # noqa: B006 - built once, kept
    if not converter:
        import opencc

        converter.append(opencc.OpenCC("s2t"))
    return converter[0].convert(text)


def variant(row):
    if row["lang"] in ("hi", "ar"):
        return romanize(row["text"]), "romanized"
    if row["lang"] == "zh":
        return traditional(row["text"]), "traditional"
    return None, None


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("synthetic", nargs="*", help="filtered synthetic CSVs")
    parser.add_argument("--out", default=str(SYNTH / "variants.csv"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    cv, holdout = load_rows()
    sources = [
        {**row, "source_id": row["id"]} for row in cv + holdout if row["lang"] in SHARE
    ]
    for path in args.synthetic:
        sources += [row for row in read_rows(path) if row["lang"] in SHARE]

    rng = random.Random(args.seed)
    out = []
    for row in sources:
        if rng.random() >= SHARE[row["lang"]]:
            continue
        text, method = variant(row)
        if text and text != row["text"]:
            out.append(
                {
                    "id": f"{method}-{row['id']}",
                    "text": text,
                    "label": row["label"],
                    "lang": row["lang"],
                    "source_id": row["source_id"],
                    "method": method,
                }
            )
    write_rows(args.out, out, ["id", "text", "label", "lang", "source_id", "method"])
    print(f"{len(out)} variants -> {args.out}")


if __name__ == "__main__":
    main()
