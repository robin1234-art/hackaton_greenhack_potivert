"""Score every training prompt with an already fine-tuned teacher.

Writes benchmark/results/teacher/<name>/scores.csv with one row per prompt of
train.csv (CV and holdout): id, split, lang, label and the teacher's logit
margin (logit unsafe - logit safe). Distilled students read it to learn from
soft labels; they only ever fit on the rows the benchmark gives them, so the
holdout scores are used for evaluation only.

With --extra, synthetic prompts (data/synth/*.kept.csv) are scored too and
appended: distilled students learning from them need their soft labels, and
benchmark.synth.filter can drop those the teacher confidently contradicts
(use a teacher trained on real prompts only for that).

    uv run --group bench python -m benchmark.teacher_scores \
        --model Potivert/mmbert-safety
"""

import argparse
import csv
import json
import time

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from benchmark.data import load_rows, load_synthetic
from benchmark.teacher import RESULTS, accuracy_by_lang, pick_device


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", required=True, help="Hugging Face id or local path")
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--unsafe-index", type=int, help="logit index of 'unsafe'")
    parser.add_argument("--name", help="results folder (default: from --model)")
    parser.add_argument("--extra", nargs="+", default=[], help="synthetic CSVs")
    return parser.parse_args()


def unsafe_index(model, forced):
    if forced is not None:
        return forced
    labels = {v.lower(): int(k) for k, v in model.config.id2label.items()}
    for key in ("unsafe", "label_1", "1", "harmful", "toxic"):
        if key in labels:
            return labels[key]
    raise SystemExit(f"can't tell which label is unsafe in {labels}: --unsafe-index")


def main():
    args = parse_args()
    device = pick_device()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model)
    model.to(device).eval()
    if model.config.num_labels != 2:
        raise SystemExit(f"expected 2 labels, got {model.config.num_labels}")
    pos = unsafe_index(model, args.unsafe_index)
    print(f"device {device} | labels {model.config.id2label} | unsafe = {pos}")

    cv_rows, holdout_rows = load_rows()
    synthetic = load_synthetic(*args.extra) if args.extra else []
    rows = cv_rows + holdout_rows + synthetic
    enc = tokenizer(
        [r["text"] for r in rows], truncation=True, max_length=args.max_length
    )
    feats = [{k: enc[k][i] for k in enc} for i in range(len(rows))]
    order = sorted(range(len(rows)), key=lambda i: len(feats[i]["input_ids"]))
    margins = np.zeros(len(rows), dtype=np.float32)
    start = time.time()
    with torch.inference_mode():
        for b in range(0, len(order), args.batch_size):
            idx = order[b : b + args.batch_size]
            batch = tokenizer.pad([feats[i] for i in idx], return_tensors="pt")
            logits = model(**{k: v.to(device) for k, v in batch.items()}).logits
            logits = logits.float().cpu().numpy()
            margins[idx] = logits[:, pos] - logits[:, 1 - pos]
            if (b // args.batch_size) % 50 == 0:
                print(f"  {b + len(idx)}/{len(rows)}", flush=True)

    name = args.name or args.model.rstrip("/").split("/")[-1]
    out = RESULTS / name
    out.mkdir(parents=True, exist_ok=True)
    with (out / "scores.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["id", "split", "lang", "label", "margin"])
        for row, m in zip(rows, margins, strict=True):
            writer.writerow(
                [row["id"], row["split"], row["lang"], row["label"], f"{m:.5f}"]
            )
    probs = 1 / (1 + np.exp(-margins))
    n_cv = len(cv_rows)
    summary = {
        "model": args.model,
        "max_length": args.max_length,
        "minutes": round((time.time() - start) / 60, 1),
        # In-sample if the teacher was trained on these rows: not a fair score.
        "cv_rows_accuracy": accuracy_by_lang(cv_rows, probs[:n_cv]),
        "holdout_accuracy": accuracy_by_lang(
            holdout_rows, probs[n_cv : n_cv + len(holdout_rows)]
        ),
    }
    if synthetic:
        summary["synthetic_agreement"] = accuracy_by_lang(
            synthetic, probs[n_cv + len(holdout_rows) :]
        )
    (out / "scores_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
