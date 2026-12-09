"""Shared helpers: language codes, CSV I/O, sentence chunks and chrF."""

import csv
import re
from collections import Counter
from pathlib import Path

V1_LANGUAGES = ["en", "de", "es", "fr", "it", "nl"]
NEW_LANGUAGES = ["zh", "ja", "ko", "th", "ar", "hi"]

# FLORES-200 codes used by NLLB.
NLLB = {
    "en": "eng_Latn",
    "de": "deu_Latn",
    "es": "spa_Latn",
    "fr": "fra_Latn",
    "it": "ita_Latn",
    "nl": "nld_Latn",
    "zh": "zho_Hans",
    "ja": "jpn_Jpan",
    "ko": "kor_Hang",
    "th": "tha_Thai",
    "ar": "arb_Arab",
    "hi": "hin_Deva",
}
# Written without spaces between words (or sentences, for zh and ja).
NO_SPACES = {"zh", "ja", "th"}

COLUMNS = ["id", "text", "label", "lang", "source_id", "method"]

# Unicode ranges of the v2 scripts, checked in this order: Japanese mixes kana
# with Chinese characters, so kana come first.
SCRIPTS = [
    ("ja", [(0x3040, 0x30FF)]),  # hiragana, katakana
    ("ko", [(0xAC00, 0xD7AF), (0x1100, 0x11FF), (0x3130, 0x318F)]),  # hangul
    ("th", [(0x0E00, 0x0E7F)]),
    ("ar", [(0x0600, 0x06FF), (0x0750, 0x077F), (0xFB50, 0xFDFF), (0xFE70, 0xFEFF)]),
    ("hi", [(0x0900, 0x097F)]),  # devanagari
    ("zh", [(0x4E00, 0x9FFF), (0x3400, 0x4DBF)]),  # CJK ideographs
]


def script_share(text, lang):
    """Share of the letters of text written in the script of a v2 language."""
    ranges = dict(SCRIPTS)[lang]
    letters = [ord(c) for c in text if c.isalpha()]
    if not letters:
        return 0.0
    inside = sum(any(lo <= p <= hi for lo, hi in ranges) for p in letters)
    return inside / len(letters)


def script_language(text):
    """The v2 language whose script appears in text, or None (Latin only)."""
    points = {ord(c) for c in text}
    for lang, ranges in SCRIPTS:
        if any(lo <= p <= hi for p in points for lo, hi in ranges):
            return lang
    return None


def read_rows(path):
    with Path(path).open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def write_rows(path, rows, columns=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = columns or (list(rows[0]) if rows else COLUMNS)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


SENTENCE_END = re.compile(r"(?<=[.!?。！？])\s+|(?<=[。！？])")


def chunks(text, max_chars=400):
    """Split text into lines, and long lines into sentence groups of at most
    about max_chars. Returns a list of lines, each a list of chunks; join with
    join_chunks after translating every chunk."""
    lines = []
    for line in text.split("\n"):
        if len(line) <= max_chars:
            lines.append([line])
            continue
        parts, current = [], ""
        for sentence in SENTENCE_END.split(line):
            if current and len(current) + len(sentence) > max_chars:
                parts.append(current)
                current = sentence
            else:
                current = f"{current} {sentence}".strip() if current else sentence
        if current:
            parts.append(current)
        # A single sentence longer than max_chars: cut it on spaces or hard.
        lines.append([p for part in parts for p in hard_cut(part, 2 * max_chars)])
    return lines


def hard_cut(text, limit):
    while len(text) > limit:
        cut = text.rfind(" ", 0, limit)
        cut = cut if cut > limit // 2 else limit
        yield text[:cut]
        text = text[cut:].lstrip()
    yield text


def join_chunks(lines, lang):
    glue = "" if lang in NO_SPACES else " "
    return "\n".join(glue.join(c for c in line if c) for line in lines)


def char_ngrams(text, n):
    text = "".join(text.split())
    return Counter(text[i : i + n] for i in range(len(text) - n + 1))


def chrf(hypothesis, reference, max_n=6, beta=2.0):
    """chrF score in [0, 100] (Popović 2015), whitespace ignored."""
    precisions, recalls = [], []
    for n in range(1, max_n + 1):
        hyp, ref = char_ngrams(hypothesis, n), char_ngrams(reference, n)
        if not hyp or not ref:
            continue
        overlap = sum((hyp & ref).values())
        precisions.append(overlap / sum(hyp.values()))
        recalls.append(overlap / sum(ref.values()))
    if not precisions:
        return 0.0
    p, r = sum(precisions) / len(precisions), sum(recalls) / len(recalls)
    if p + r == 0:
        return 0.0
    return 100 * (1 + beta**2) * p * r / (beta**2 * p + r)
