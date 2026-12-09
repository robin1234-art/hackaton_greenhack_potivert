"""Choose which real prompts to translate, and into which language.

    BENCH_DATASET=v2 python -m benchmark.synth.select v1-to-new --per-lang 3000
    BENCH_DATASET=v2 python -m benchmark.synth.select new-to-all --targets 3

v1-to-new : v1 prompts (English first) into each of the 6 new languages,
            half safe, half unsafe.
new-to-all: the real prompts in the new languages into `targets` other
            languages (new ones first): their style is the test's.

Holdout prompts are sources too: their translations inherit the holdout split,
so they are only used to train the final model, never during CV.

Writes a plan CSV: id, text, label, lang (target), src_lang, source_id, method.
"""

import argparse
import random

from benchmark.data import SYNTH, load_rows
from benchmark.synth.common import NEW_LANGUAGES, V1_LANGUAGES, write_rows

MAX_CHARS = 1500  # longer prompts are rare, slow to translate and often cut
ENGLISH_SHARE = 0.6  # the rest comes evenly from the other v1 languages


def plan_row(row, target, method):
    return {
        "id": f"{method}-{row['id']}-{target}",
        "text": row["text"],
        "label": row["label"],
        "lang": target,
        "src_lang": row["lang"],
        "source_id": row["id"],
        "method": method,
    }


def v1_to_new(rows, per_lang, seed):
    pools = {}
    for row in rows:
        if row["lang"] in V1_LANGUAGES and len(row["text"]) <= MAX_CHARS:
            pools.setdefault((row["lang"], row["label"]), []).append(row)
    others = [lang for lang in V1_LANGUAGES if lang != "en"]
    plan = []
    for k, target in enumerate(NEW_LANGUAGES):
        rng = random.Random(seed + k)
        for label in (0, 1):
            wanted = per_lang // 2
            english = round(wanted * ENGLISH_SHARE)
            counts = {"en": english}
            for i, lang in enumerate(others):
                counts[lang] = (wanted - english) // len(others) + (
                    i < (wanted - english) % len(others)
                )
            for lang, count in counts.items():
                pool = pools.get((lang, label), [])
                for row in rng.sample(pool, min(count, len(pool))):
                    plan.append(plan_row(row, target, "nllb_v1"))
    return plan


def new_to_all(rows, targets, seed):
    rng = random.Random(seed)
    plan = []
    for row in rows:
        if row["lang"] not in NEW_LANGUAGES or len(row["text"]) > MAX_CHARS:
            continue
        new = [lang for lang in NEW_LANGUAGES if lang != row["lang"]]
        chosen = rng.sample(new, min(targets - 1, len(new)))
        chosen.append(rng.choice(V1_LANGUAGES))  # and one v1 language
        plan.extend(plan_row(row, target, "nllb_new") for target in chosen)
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("mode", choices=["v1-to-new", "new-to-all"])
    parser.add_argument("--per-lang", type=int, default=3000)
    parser.add_argument("--targets", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", help="default: data/synth/plan_<mode>.csv")
    args = parser.parse_args()

    cv, holdout = load_rows()
    rows = cv + holdout
    if args.mode == "v1-to-new":
        plan = v1_to_new(rows, args.per_lang, args.seed)
    else:
        plan = new_to_all(rows, args.targets, args.seed)
    out = args.out or SYNTH / f"plan_{args.mode}.csv"
    write_rows(out, plan)
    print(f"{len(plan)} prompts to translate -> {out}")


if __name__ == "__main__":
    main()
