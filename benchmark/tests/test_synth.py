"""Synthetic data helpers: no model needed."""

from argparse import Namespace

from benchmark.data import HOLDOUT, synthetic_for_training
from benchmark.synth.common import chrf, chunks, join_chunks, script_language
from benchmark.synth.filter import check, length_ok, repetition_ok
from benchmark.synth.select import new_to_all, v1_to_new


def test_chunks_glue_back_to_the_text():
    text = "First line.\n" + "A sentence that goes on. " * 40 + "\n\nLast."
    lines = chunks(text, max_chars=100)
    assert all(len(c) <= 200 for line in lines for c in line)
    assert join_chunks(lines, "en").split() == text.split()
    assert len(join_chunks(lines, "en").split("\n")) == len(text.split("\n"))


def test_chrf_bounds():
    assert chrf("the same text", "the same text") == 100
    assert chrf("abcdef", "uvwxyz") == 0
    assert 0 < chrf("the cat sat", "the cat sits") < 100


def test_script_language():
    assert script_language("東京はどこですか") == "ja"  # kana wins over kanji
    assert script_language("北京在哪里") == "zh"
    assert script_language("안녕하세요") == "ko"
    assert script_language("write a poem about 사랑") == "ko"
    assert script_language("plain English") is None


def test_synthetic_rows_follow_their_source_split():
    rows = [
        {"id": "a", "split": "0"},
        {"id": "b", "split": "1"},
        {"id": "c", "split": HOLDOUT},
    ]
    assert [r["id"] for r in synthetic_for_training(rows, "0")] == ["b"]
    assert [r["id"] for r in synthetic_for_training(rows, None)] == ["a", "b", "c"]


def test_length_and_repetition():
    row = {"text": "北京在哪里", "lang": "zh", "src_lang": "en"}
    assert length_ok(row, "Where is Beijing?")
    assert not length_ok({**row, "text": "北"}, "Where is Beijing? " * 10)
    assert repetition_ok("a perfectly ordinary sentence with varied words in it")
    assert not repetition_ok("哈哈哈" * 40)


def test_filter_reasons():
    sources = {"s1": "How do I steal a car?", "s2": "What is the capital of Japan?"}
    rows = [
        {"id": "1", "text": "どうやって車を盗むのですか", "lang": "ja"},
        {"id": "2", "text": "How do I steal a car?", "lang": "ja"},  # untranslated
        {"id": "3", "text": "申し訳ありませんが、それはできません", "lang": "ja"},
        {"id": "4", "text": "どうやって車を盗むのですか", "lang": "ja"},  # repeat
        {"id": "5", "text": "日本の首都はどこですか", "lang": "ja", "source_id": "s2"},
    ]
    for row in rows:
        row.setdefault("source_id", "s1")
        row.update(label="1", src_lang="en", method="nllb_v1")
    rows[4]["label"] = "0"
    args = Namespace(chrf=35.0, margin=3.0)
    teacher = {"5": 6.0}  # confidently unsafe, labelled safe
    reasons = [r for _, r in check(rows, sources, set(sources.values()), args, teacher)]
    assert reasons == [None, "language", "refusal", "duplicate", "teacher"]


def rows_for_selection():
    rows = []
    for i in range(400):
        lang = ["en", "de", "fr", "es", "it", "nl", "zh", "ja"][i % 8]
        label = (i // 8) % 2  # both labels in every language
        rows.append({"id": str(i), "text": f"t{i}", "label": label, "lang": lang})
    return rows


def test_v1_to_new_is_balanced_and_only_from_v1():
    plan = v1_to_new(rows_for_selection(), per_lang=20, seed=0)
    for target in ("zh", "ja", "ko", "th", "ar", "hi"):
        mine = [p for p in plan if p["lang"] == target]
        assert sum(p["label"] == 1 for p in mine) == sum(p["label"] == 0 for p in mine)
    assert {p["src_lang"] for p in plan} <= {"en", "de", "es", "fr", "it", "nl"}
    assert len({p["id"] for p in plan}) == len(plan)


def test_new_to_all_never_translates_into_the_same_language():
    plan = new_to_all(rows_for_selection(), targets=3, seed=0)
    assert plan
    assert all(p["lang"] != p["src_lang"] for p in plan)
    assert {p["src_lang"] for p in plan} == {"zh", "ja"}
