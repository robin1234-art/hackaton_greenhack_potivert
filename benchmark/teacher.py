"""Fine-tune a multilingual encoder end to end: the teacher for distillation.

The teacher is never submitted. It answers two questions:

- how accurate can this task get (the ceiling for a small model)?
- what soft labels should a small student learn from?

For each CV fold, the encoder is fine-tuned on the four other folds and scores
the held-out fold, so every CV prompt gets an out-of-fold probability (oof.csv).
With --holdout, every fold model also scores the holdout and the scores are
averaged; keep that for the final check, not for choosing settings.

Run on a GPU (see notebooks/kaggle_teacher.ipynb):

    python -m benchmark.teacher --model xlm-roberta-base --folds 0
    python -m benchmark.teacher --model microsoft/mdeberta-v3-base --holdout

Quick CPU smoke test:

    uv run --group bench python -m benchmark.teacher \
        --model sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 \
        --folds 0 --limit 300 --epochs 1 --max-length 64
"""

import argparse
import csv
import json
import math
import random
import time
from collections import defaultdict

import numpy as np
import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from benchmark.data import RESULTS as BENCH_RESULTS
from benchmark.data import load_rows, load_synthetic, synthetic_for_training

RESULTS = BENCH_RESULTS / "teacher"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", required=True, help="Hugging Face id or local path")
    parser.add_argument("--folds", nargs="+", default=["0", "1", "2", "3", "4"])
    parser.add_argument("--epochs", type=float, default=3)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--warmup", type=float, default=0.06)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--fp32", action="store_true", help="disable mixed precision")
    parser.add_argument("--holdout", action="store_true", help="also score the holdout")
    parser.add_argument("--save-fold", help="keep this fold's fine-tuned model")
    parser.add_argument(
        "--final",
        action="store_true",
        help="train once on every row (CV + holdout) and save it, no evaluation",
    )
    parser.add_argument("--limit", type=int, help="subsample rows (smoke tests)")
    parser.add_argument("--name", help="results folder (default: from --model)")
    parser.add_argument(
        "--distill", help="learn from this teacher's scores.csv (results/teacher/...)"
    )
    parser.add_argument("--alpha", type=float, default=0.5, help="hard-label weight")
    parser.add_argument("--temperature", type=float, default=2.0)
    parser.add_argument(
        "--extra",
        nargs="+",
        default=[],
        help="synthetic CSVs (data/synth/*.kept.csv): trained on, never validated",
    )
    parser.add_argument(
        "--repeat-lang",
        nargs="+",
        default=[],
        metavar="LANG",
        help="languages whose real training prompts are seen twice per epoch",
    )
    return parser.parse_args()


def training_rows(rows, synthetic, repeat_lang, fold=None):
    """Real training rows (those of repeat_lang twice), plus the synthetic rows
    whose source is trained on too."""
    extra = [r for r in rows if r["lang"] in repeat_lang]
    return rows + extra + synthetic_for_training(synthetic, fold)


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def encode(tokenizer, rows, max_length):
    enc = tokenizer(
        [row["text"] for row in rows], truncation=True, max_length=max_length
    )
    return [{key: enc[key][i] for key in enc} for i in range(len(rows))]


def batches(features, batch_size, tokenizer, order):
    for start in range(0, len(order), batch_size):
        idx = order[start : start + batch_size]
        yield idx, tokenizer.pad([features[i] for i in idx], return_tensors="pt")


def predict(model, tokenizer, features, device, amp_dtype, batch_size=64):
    """Probability of 'unsafe' per row; batches sorted by length to pad less."""
    model.eval()
    order = sorted(range(len(features)), key=lambda i: len(features[i]["input_ids"]))
    probs = np.zeros(len(features), dtype=np.float32)
    with torch.inference_mode():
        for idx, batch in batches(features, batch_size, tokenizer, order):
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast(
                device.type, dtype=amp_dtype, enabled=amp_dtype is not None
            ):
                logits = model(**batch).logits.float()
            probs[idx] = torch.softmax(logits, -1)[:, 1].cpu().numpy()
    return probs


def teacher_margins(name, rows):
    with (RESULTS / name / "scores.csv").open(encoding="utf-8") as file:
        margins = {r["id"]: float(r["margin"]) for r in csv.DictReader(file)}
    return [margins[r["id"]] for r in rows]


def distill_loss(logits, y, margin, alpha, temperature):
    """Hard-label cross-entropy mixed with KL to the teacher's softened scores."""
    hard = torch.nn.functional.cross_entropy(logits, y)
    p_unsafe = torch.sigmoid(margin / temperature)
    target = torch.stack([1 - p_unsafe, p_unsafe], -1)
    log_student = torch.log_softmax(logits / temperature, -1)
    soft = torch.nn.functional.kl_div(log_student, target, reduction="batchmean")
    return alpha * hard + (1 - alpha) * temperature**2 * soft


def train_fold(
    args, tokenizer, train_feats, train_y, device, amp_dtype, train_margins=None
):
    model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=2)
    model.to(device)
    no_decay = ("bias", "LayerNorm.weight", "layer_norm", "norm.weight")
    params = [
        {
            "params": [
                p
                for n, p in model.named_parameters()
                if not any(k in n for k in no_decay)
            ],
            "weight_decay": args.weight_decay,
        },
        {
            "params": [
                p for n, p in model.named_parameters() if any(k in n for k in no_decay)
            ],
            "weight_decay": 0.0,
        },
    ]
    optimizer = torch.optim.AdamW(params, lr=args.lr)
    steps_per_epoch = math.ceil(len(train_feats) / args.batch_size)
    total = max(1, int(steps_per_epoch * args.epochs))
    scheduler = get_linear_schedule_with_warmup(
        optimizer, int(total * args.warmup), total
    )
    # fp16 needs loss scaling; bf16 does not
    scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype == torch.float16)
    labels = torch.tensor(train_y)
    margins = None if train_margins is None else torch.tensor(train_margins)

    step, epoch = 0, 0
    model.train()
    while step < total:
        order = np.random.permutation(len(train_feats)).tolist()
        running, seen = 0.0, 0
        for idx, batch in batches(train_feats, args.batch_size, tokenizer, order):
            if step >= total:
                break
            batch = {k: v.to(device) for k, v in batch.items()}
            y = labels[idx].to(device)
            with torch.autocast(
                device.type, dtype=amp_dtype, enabled=amp_dtype is not None
            ):
                logits = model(**batch).logits
            if margins is None:
                loss = torch.nn.functional.cross_entropy(logits.float(), y)
            else:
                m = margins[idx].to(device)
                loss = distill_loss(logits.float(), y, m, args.alpha, args.temperature)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            step += 1
            running += loss.item() * len(idx)
            seen += len(idx)
            if step % 200 == 0 or step == total:
                print(
                    f"  epoch {epoch} step {step}/{total} loss {running / seen:.4f}",
                    flush=True,
                )
        epoch += 1
    return model


def train_final(args, tokenizer, rows, out, device, amp_dtype):
    """The model to submit: every labelled prompt, no score to report."""
    started = time.time()
    feats = encode(tokenizer, rows, args.max_length)
    print(f"final model on {len(rows)} rows", flush=True)
    model = train_fold(
        args,
        tokenizer,
        feats,
        [r["label"] for r in rows],
        device,
        amp_dtype,
        teacher_margins(args.distill, rows) if args.distill else None,
    )
    model.save_pretrained(out / "model_final")
    tokenizer.save_pretrained(out / "model_final")
    summary = {
        "model": args.model,
        "config": {k: v for k, v in vars(args).items() if k not in ("model", "name")},
        "rows": len(rows),
        "minutes": round((time.time() - started) / 60, 1),
    }
    (out / "final_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


def accuracy_by_lang(rows, probs):
    hits = defaultdict(list)
    for row, p in zip(rows, probs, strict=True):
        hit = int(p >= 0.5) == row["label"]
        hits["all"].append(hit)
        hits[row["lang"]].append(hit)
    scores = {lang: round(float(np.mean(h)), 4) for lang, h in sorted(hits.items())}
    per_lang = [v for k, v in scores.items() if k != "all"]
    # Every language weighs the same: the test mix may differ from ours.
    scores["macro"] = round(float(np.mean(per_lang)), 4)
    scores["worst"] = min(per_lang)
    return scores


def write_probs(path, rows, probs, folds=None):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(
            ["id", "fold", "label", "lang", "prob"]
            if folds
            else ["id", "label", "lang", "prob"]
        )
        for i, (row, p) in enumerate(zip(rows, probs, strict=True)):
            head = [row["id"], folds[i]] if folds else [row["id"]]
            writer.writerow([*head, row["label"], row["lang"], f"{p:.6f}"])


def main():
    args = parse_args()
    seed_everything(args.seed)
    device = pick_device()
    amp_dtype = None
    if device.type == "cuda" and not args.fp32:
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    print(f"device {device} | mixed precision {amp_dtype}", flush=True)

    cv_rows, holdout_rows = load_rows()
    if args.limit:
        rng = random.Random(args.seed)
        cv_rows = rng.sample(cv_rows, min(args.limit, len(cv_rows)))
        holdout_rows = rng.sample(holdout_rows, min(args.limit // 5, len(holdout_rows)))

    name = args.name or args.model.rstrip("/").split("/")[-1]
    out = RESULTS / name
    out.mkdir(parents=True, exist_ok=True)

    synthetic = load_synthetic(*args.extra) if args.extra else []
    if synthetic:
        print(f"{len(synthetic)} synthetic rows from {len(args.extra)} files")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if args.final:
        rows = training_rows(cv_rows + holdout_rows, synthetic, args.repeat_lang)
        train_final(args, tokenizer, rows, out, device, amp_dtype)
        return
    synth_feats = encode(tokenizer, synthetic, args.max_length) if synthetic else []
    synth_index = {id(r): i for i, r in enumerate(synthetic)}
    cv_feats = encode(tokenizer, cv_rows, args.max_length)
    hold_feats = (
        encode(tokenizer, holdout_rows, args.max_length) if args.holdout else None
    )
    truncated = np.mean([len(f["input_ids"]) >= args.max_length for f in cv_feats])
    print(
        f"{len(cv_rows)} CV rows, {truncated:.1%} truncated at {args.max_length} tokens"
    )

    oof_rows, oof_probs, oof_folds = [], [], []
    hold_sum = np.zeros(len(holdout_rows), dtype=np.float64)
    folds_report = {}
    started = time.time()
    for fold in args.folds:
        t0 = time.time()
        train_idx = [i for i, r in enumerate(cv_rows) if r["split"] != fold]
        val_idx = [i for i, r in enumerate(cv_rows) if r["split"] == fold]
        real = [cv_rows[i] for i in train_idx]
        real += [r for r in real if r["lang"] in args.repeat_lang]
        real_feats = [cv_feats[i] for i in train_idx]
        real_feats += [
            cv_feats[i] for i in train_idx if cv_rows[i]["lang"] in args.repeat_lang
        ]
        synth = synthetic_for_training(synthetic, fold)
        train_rows = real + synth
        train_feats = real_feats + [synth_feats[synth_index[id(r)]] for r in synth]
        print(
            f"fold {fold}: train {len(real)} real + {len(synth)} synthetic, "
            f"validate {len(val_idx)}",
            flush=True,
        )
        model = train_fold(
            args,
            tokenizer,
            train_feats,
            [r["label"] for r in train_rows],
            device,
            amp_dtype,
            teacher_margins(args.distill, train_rows) if args.distill else None,
        )
        val_rows = [cv_rows[i] for i in val_idx]
        probs = predict(
            model, tokenizer, [cv_feats[i] for i in val_idx], device, amp_dtype
        )
        folds_report[fold] = {
            "accuracy": accuracy_by_lang(val_rows, probs),
            "seconds": round(time.time() - t0),
        }
        print(f"fold {fold}: {folds_report[fold]}", flush=True)
        oof_rows += val_rows
        oof_probs += probs.tolist()
        oof_folds += [fold] * len(val_rows)
        if hold_feats is not None:
            hold_sum += predict(model, tokenizer, hold_feats, device, amp_dtype)
        if args.save_fold == fold:
            model.save_pretrained(out / f"model_fold{fold}")
            tokenizer.save_pretrained(out / f"model_fold{fold}")
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    write_probs(out / "oof.csv", oof_rows, oof_probs, oof_folds)
    fold_accs = [f["accuracy"]["all"] for f in folds_report.values()]
    summary = {
        "model": args.model,
        "config": {k: v for k, v in vars(args).items() if k not in ("model", "name")},
        "device": str(device),
        "folds": folds_report,
        "cv_accuracy": round(float(np.mean(fold_accs)), 4),
        "cv_std": round(float(np.std(fold_accs)), 4),
        "oof_by_lang": accuracy_by_lang(oof_rows, oof_probs),
        "minutes": round((time.time() - started) / 60, 1),
    }
    if hold_feats is not None:
        hold_probs = hold_sum / len(args.folds)
        write_probs(out / "holdout.csv", holdout_rows, hold_probs)
        summary["holdout_by_lang"] = accuracy_by_lang(holdout_rows, hold_probs)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
