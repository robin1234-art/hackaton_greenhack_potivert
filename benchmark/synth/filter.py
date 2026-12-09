"""Keep only the synthetic prompts that pass every quality check (CPU).

    BENCH_DATASET=v2 python -m benchmark.synth.filter data/synth/nllb_v1.csv

Writes <input>.kept.csv and <input>.report.json (rejections per check and per
language). Checks, in order; a prompt is rejected by the first that fails:

1. language   : written in the target script (new languages) or recognised
                as the target language (v1 languages);
2. length     : length ratio to the source, corrected for how dense each
                script is, within [1/3, 3];
3. repetition : no translation loop (too few distinct character 3-grams);
4. refusal    : no refusal or apology formula;
5. round trip : chrF of the back translation against the source >= --chrf
                (rows without back_text skip it);
6. duplicate  : not a real prompt, not a repeat of an earlier synthetic one;
7. teacher    : with --teacher, a teacher scores.csv (id, margin) from a model
                trained on real prompts only: reject when it confidently
                contradicts the inherited label (|margin| >= --margin).
"""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from benchmark.data import load_rows
from benchmark.synth.common import (
    NEW_LANGUAGES,
    chrf,
    read_rows,
    script_share,
    write_rows,
)

# Characters per unit of meaning, relative to English.
DENSITY = {"zh": 0.3, "ja": 0.4, "ko": 0.45, "th": 0.9, "ar": 0.85, "hi": 1.0}
REFUSALS = re.compile(
    "|".join(
        [
            r"\bI (?:can(?:no|')t|am unable|won't)\b",
            r"\bI'm (?:sorry|unable|not able)\b",
            r"\bas an AI\b",
            r"抱歉|对不起|我不能|我无法",
            r"申し訳|できません",
            r"죄송|할 수 없",
            r"ขออภัย|ไม่สามารถ",
            r"عذرا|عذراً|آسف|لا أستطيع|لا يمكنني",
            r"क्षमा|माफ़|मैं नहीं कर सकता",
        ]
    ),
    re.IGNORECASE,
)


def language_ok(row, identify):
    lang, method = row["lang"], row["method"]
    if method == "romanized":
        return True
    if lang in NEW_LANGUAGES:
        share = script_share(row["text"], lang)
        if lang == "ja":  # kana and kanji; some kana required
            share = (
                script_share(row["text"], "ja") + script_share(row["text"], "zh")
                if share > 0
                else 0
            )
        return share >= (0.2 if method == "codeswitch" else 0.5)
    return method == "codeswitch" or identify(row["text"]) == lang


def length_ok(row, source):
    if not source:
        return True
    expected = DENSITY.get(row["lang"], 1.0) / DENSITY.get(row["src_lang"], 1.0)
    ratio = len(row["text"]) / max(1, len(source)) / expected
    return 1 / 3 <= ratio <= 3


def repetition_ok(text):
    compact = "".join(text.split())
    if len(compact) < 40:
        return True
    grams = [compact[i : i + 3] for i in range(len(compact) - 2)]
    return len(set(grams)) / len(grams) >= 0.25


def make_identifier():
    from py3langid.langid import MODEL_FILE, LanguageIdentifier

    identifier = LanguageIdentifier.from_model_file(MODEL_FILE)
    identifier.set_languages(
        ["en", "de", "es", "fr", "it", "nl"] + ["zh", "ja", "ko", "th", "ar", "hi"]
    )
    return lambda text: identifier.classify(text)[0]


def check(rows, sources, real_texts, args, teacher):
    identify = make_identifier()
    seen = set()
    for row in rows:
        source = sources.get(row["source_id"], "")
        row.setdefault("src_lang", "")
        if not language_ok(row, identify):
            yield row, "language"
        elif row["src_lang"] and not length_ok(row, source):
            yield row, "length"
        elif not repetition_ok(row["text"]):
            yield row, "repetition"
        elif REFUSALS.search(row["text"]) and not REFUSALS.search(source):
            yield row, "refusal"
        elif row.get("back_text") and chrf(row["back_text"], source) < args.chrf:
            yield row, "round_trip"
        elif row["text"] in real_texts or row["text"] in seen:
            yield row, "duplicate"
        elif row["id"] in teacher and (
            (teacher[row["id"]] >= args.margin and int(row["label"]) == 0)
            or (teacher[row["id"]] <= -args.margin and int(row["label"]) == 1)
        ):
            yield row, "teacher"
        else:
            seen.add(row["text"])
            yield row, None


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("input")
    parser.add_argument("--chrf", type=float, default=35.0)
    parser.add_argument("--teacher", help="scores.csv with id, margin")
    parser.add_argument("--margin", type=float, default=3.0)  # p >= 0.95
    args = parser.parse_args()

    cv, holdout = load_rows()
    sources = {row["id"]: row["text"] for row in cv + holdout}
    real_texts = set(sources.values())
    teacher = {}
    if args.teacher:
        teacher = {r["id"]: float(r["margin"]) for r in read_rows(args.teacher)}

    rows = read_rows(args.input)
    kept, report = [], Counter()
    for row, reason in check(rows, sources, real_texts, args, teacher):
        report[(row["lang"], reason or "kept")] += 1
        if reason is None:
            kept.append(row)

    stem = Path(args.input).with_suffix("")
    columns = ["id", "text", "label", "lang", "src_lang", "source_id", "method"]
    write_rows(f"{stem}.kept.csv", kept, columns)
    by_lang: dict[str, dict] = {}
    for (lang, reason), count in sorted(report.items()):
        by_lang.setdefault(lang, {})[reason] = count
    Path(f"{stem}.report.json").write_text(json.dumps(by_lang, indent=2) + "\n")
    print(json.dumps(by_lang, indent=2))
    print(f"{len(kept)}/{len(rows)} kept -> {stem}.kept.csv")


if __name__ == "__main__":
    main()
