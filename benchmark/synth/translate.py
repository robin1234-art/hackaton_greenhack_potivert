"""Translate prompts with NLLB-200 (GPU; see notebooks/kaggle_synth.ipynb).

Forward: a plan from benchmark.synth.select -> synthetic prompts.

    python -m benchmark.synth.translate forward data/synth/plan_v1-to-new.csv \
        --out data/synth/nllb_v1.csv --model facebook/nllb-200-distilled-1.3B

Back: add back_text, each synthetic prompt translated back into its source
language, for the round-trip filter (benchmark.synth.filter).

    python -m benchmark.synth.translate back data/synth/nllb_v1.csv

A dedicated translation model, not an instruction-tuned LLM: those refuse or
soften unsafe prompts, which would make the inherited label wrong.

Long prompts are cut into lines and sentence groups, translated piece by
piece and glued back. With --codeswitch p, a share p of the multi-piece
prompts also gives a code-switched copy: some pieces stay in the source
language (method "codeswitch").
"""

import argparse
import random
import time

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from benchmark.synth.common import NLLB, chunks, join_chunks, read_rows, write_rows


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class Translator:
    def __init__(self, model, batch_tokens=4096, beams=2, device=None):
        self.device = device or pick_device()
        self.tokenizer = AutoTokenizer.from_pretrained(model)
        dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model, dtype=dtype)
        self.model.to(self.device).eval()
        self.batch_tokens = batch_tokens
        self.beams = beams

    def translate(self, texts, src, tgt):
        """Translate texts (all in language src) into tgt, in order."""
        self.tokenizer.src_lang = NLLB[src]
        target_id = self.tokenizer.convert_tokens_to_ids(NLLB[tgt])
        ids = self.tokenizer(texts, truncation=True, max_length=512)["input_ids"]
        order = sorted(range(len(texts)), key=lambda i: len(ids[i]))
        out = [""] * len(texts)
        start = 0
        while start < len(order):
            end = start + 1
            while (
                end < len(order)
                and (end + 1 - start) * len(ids[order[end]]) * self.beams
                <= self.batch_tokens
            ):
                end += 1
            batch = order[start:end]
            width = max(len(ids[i]) for i in batch)
            encoded = self.tokenizer.pad(
                {"input_ids": [ids[i] for i in batch]}, return_tensors="pt"
            ).to(self.device)
            with torch.inference_mode():
                generated = self.model.generate(
                    **encoded,
                    forced_bos_token_id=target_id,
                    num_beams=self.beams,
                    max_new_tokens=int(width * 2) + 16,
                    no_repeat_ngram_size=4,
                )
            decoded = self.tokenizer.batch_decode(generated, skip_special_tokens=True)
            for i, text in zip(batch, decoded, strict=True):
                out[i] = text.strip()
            start = end
        return out


def translate_rows(translator, rows, src_key, tgt_key):
    """Translate row["text"] from row[src_key] into row[tgt_key], piece by piece.
    Returns, per row, (source pieces, translated pieces) as nested lists."""
    pieces = [chunks(row["text"]) for row in rows]
    groups: dict[tuple, list] = {}
    for r, lines in enumerate(pieces):
        for li, line in enumerate(lines):
            for ci, piece in enumerate(line):
                if piece.strip():
                    key = (rows[r][src_key], rows[r][tgt_key])
                    groups.setdefault(key, []).append((r, li, ci, piece))
    translated = [[[""] * len(line) for line in lines] for lines in pieces]
    for (src, tgt), items in groups.items():
        started = time.time()
        outputs = translator.translate([item[3] for item in items], src, tgt)
        for (r, li, ci, _), text in zip(items, outputs, strict=True):
            translated[r][li][ci] = text
        print(f"{src}->{tgt}: {len(items)} pieces, {time.time() - started:.0f} s")
    return pieces, translated


def forward(args, translator):
    plan = read_rows(args.input)
    pieces, translated = translate_rows(translator, plan, "src_lang", "lang")
    rng = random.Random(args.seed)
    out, switched = [], []
    for row, source, target in zip(plan, pieces, translated, strict=True):
        out.append({**row, "text": join_chunks(target, row["lang"])})
        flat = [(li, ci) for li, line in enumerate(target) for ci in range(len(line))]
        if len(flat) >= 2 and rng.random() < args.codeswitch:
            mixed = [list(line) for line in target]
            for li, ci in rng.sample(flat, max(1, len(flat) // 3)):
                mixed[li][ci] = source[li][ci]
            switched.append(
                {
                    **row,
                    "id": row["id"].replace(row["method"], "codeswitch", 1),
                    "text": join_chunks(mixed, row["lang"]),
                    "method": "codeswitch",
                }
            )
    columns = ["id", "text", "label", "lang", "src_lang", "source_id", "method"]
    write_rows(args.out, out + switched, columns)
    print(f"{len(out)} translated + {len(switched)} code-switched -> {args.out}")


def back(args, translator):
    rows = read_rows(args.input)
    todo = [row for row in rows if row["method"] != "codeswitch"]
    _, translated = translate_rows(translator, todo, "lang", "src_lang")
    for row, target in zip(todo, translated, strict=True):
        row["back_text"] = join_chunks(target, row["src_lang"])
    columns = list(rows[0]) + (["back_text"] if "back_text" not in rows[0] else [])
    write_rows(args.out or args.input, rows, columns)
    print(f"{len(todo)} back-translated -> {args.out or args.input}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("direction", choices=["forward", "back"])
    parser.add_argument("input")
    parser.add_argument("--out", help="forward: required; back: default input")
    parser.add_argument("--model", default="facebook/nllb-200-distilled-1.3B")
    parser.add_argument("--batch-tokens", type=int, default=4096)
    parser.add_argument("--beams", type=int, default=2)
    parser.add_argument("--codeswitch", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limit", type=int, help="first rows only (smoke tests)")
    args = parser.parse_args()
    if args.direction == "forward" and not args.out:
        parser.error("forward needs --out")
    if args.limit:
        rows = read_rows(args.input)[: args.limit]
        args.input = f"{args.out or args.input}.limit.csv"
        write_rows(args.input, rows)

    translator = Translator(args.model, args.batch_tokens, args.beams)
    print("device", translator.device)
    (forward if args.direction == "forward" else back)(args, translator)


if __name__ == "__main__":
    main()
