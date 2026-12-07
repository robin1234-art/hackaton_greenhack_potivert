"""Small students for distillation, compared on the benchmark's 5 CV folds.

Each student is trained on hard labels, and on the teacher's soft labels when
benchmark/results/teacher/<teacher>/scores.csv exists (benchmark.teacher_scores):

- tfidf_svc / tfidf_lr: word 1-2 + char_wb 2-5 TF-IDF, linear model;
- static_lr: mean of frozen potion-multilingual static token embeddings + LR;
- static_bag: the same embedding bag, fine-tuned end to end (fastText-like);
- blend: average of tfidf_lr and static_bag probabilities.

Only fold 0 is used by default: the teacher was fine-tuned on folds 1-4, so a
student validated on any of them would learn the answers from the teacher.

Soft labels for the linear models use the usual trick: every prompt appears
twice, as unsafe with weight p and as safe with weight 1 - p.

    uv run --group bench python -m notebooks.explore_distill --teacher mmbert-safety
"""

import argparse
import csv
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from safetensors.numpy import load_file
from scipy.sparse import vstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_union
from sklearn.svm import LinearSVC
from tokenizers import Tokenizer

from benchmark.data import load_rows

ROOT = Path(__file__).resolve().parent.parent
STATIC = ROOT / "models" / "potion_multilingual"
TEACHERS = ROOT / "benchmark" / "results" / "teacher"


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--teacher", help="folder in benchmark/results/teacher")
    parser.add_argument("--temperature", type=float, default=2.0)
    parser.add_argument(
        "--alpha", type=float, default=0.5, help="weight of hard labels"
    )
    # The mmBERT teacher was trained on folds 1-4: only fold 0 is a fair test
    # of a student learning from its scores.
    parser.add_argument("--folds", nargs="+", default=["0"])
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--skip", nargs="*", default=[], help="students to skip")
    return parser.parse_args()


def teacher_probs(name, rows, temperature):
    margins = {}
    with (TEACHERS / name / "scores.csv").open(encoding="utf-8") as file:
        for row in csv.DictReader(file):
            margins[row["id"]] = float(row["margin"])
    m = np.array([margins[r["id"]] for r in rows], dtype=np.float32)
    return 1 / (1 + np.exp(-m / temperature)), 1 / (1 + np.exp(-m))


def tfidf():
    return make_union(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
        TfidfVectorizer(
            analyzer="char_wb", ngram_range=(2, 5), min_df=3, sublinear_tf=True
        ),
    )


def soft_fit(model, x, target, alpha, y):
    """Fit a sklearn classifier on a mix of hard labels and soft targets."""
    p = alpha * y + (1 - alpha) * target
    xx = vstack([x, x]) if hasattr(x, "tocsr") else np.vstack([x, x])
    yy = np.r_[np.ones(len(p)), np.zeros(len(p))]
    model.fit(xx, yy, sample_weight=np.r_[p, 1 - p] + 1e-6)
    return model


class Static:
    def __init__(self, max_tokens=256):
        self.tok = Tokenizer.from_file(str(STATIC / "tokenizer.json"))
        self.tok.no_padding()
        self.tok.no_truncation()
        tensors = load_file(str(STATIC / "model.safetensors"))
        self.emb = next(iter(tensors.values())).astype(np.float32)
        self.max_tokens = max_tokens

    def ids(self, texts):
        out = self.tok.encode_batch(list(texts), add_special_tokens=False)
        return [np.array(e.ids[: self.max_tokens] or [0], dtype=np.int64) for e in out]

    def mean(self, ids):
        return np.stack([self.emb[i].mean(0) for i in ids])


class Bag(torch.nn.Module):
    def __init__(self, emb, hidden=256, dropout=0.2):
        super().__init__()
        self.emb = torch.nn.EmbeddingBag.from_pretrained(
            torch.from_numpy(emb), freeze=False, mode="mean", sparse=True
        )
        d = emb.shape[1]
        self.head = torch.nn.Sequential(
            torch.nn.Dropout(dropout),
            torch.nn.Linear(d, hidden),
            torch.nn.GELU(),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(hidden, 1),
        )

    def forward(self, flat, offsets):
        return self.head(self.emb(flat, offsets)).squeeze(-1)


def pack(ids, idx, token_dropout=0.0, rng=None):
    seqs = [ids[i] for i in idx]
    if token_dropout and rng is not None:
        seqs = [
            s[rng.random(len(s)) >= token_dropout] if len(s) > 3 else s for s in seqs
        ]
        seqs = [s if len(s) else np.array([0]) for s in seqs]
    lengths = np.array([len(s) for s in seqs])
    offsets = np.r_[0, np.cumsum(lengths)[:-1]]
    return torch.from_numpy(np.concatenate(seqs)), torch.from_numpy(offsets)


def train_bag(emb, ids, y, target, alpha, epochs, seed=0):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = Bag(emb)
    opt_emb = torch.optim.SparseAdam(list(model.emb.parameters()), lr=3e-3)
    opt_head = torch.optim.AdamW(model.head.parameters(), lr=2e-3, weight_decay=1e-2)
    y_t = torch.tensor(y, dtype=torch.float32)
    t_t = torch.tensor(target, dtype=torch.float32)
    bce = torch.nn.functional.binary_cross_entropy_with_logits
    model.train()
    for _ in range(epochs):
        order = rng.permutation(len(ids))
        for b in range(0, len(order), 64):
            idx = order[b : b + 64]
            flat, offsets = pack(ids, idx, token_dropout=0.1, rng=rng)
            logit = model(flat, offsets)
            loss = alpha * bce(logit, y_t[idx]) + (1 - alpha) * bce(logit, t_t[idx])
            opt_emb.zero_grad()
            opt_head.zero_grad()
            loss.backward()
            opt_emb.step()
            opt_head.step()
    model.eval()
    return model


def predict_bag(model, ids):
    out = []
    with torch.no_grad():
        for b in range(0, len(ids), 512):
            flat, offsets = pack(ids, range(b, min(b + 512, len(ids))))
            out.append(torch.sigmoid(model(flat, offsets)).numpy())
    return np.concatenate(out)


def main():
    args = parse_args()
    cv_rows, _ = load_rows()  # the holdout is never read here
    y = np.array([r["label"] for r in cv_rows], dtype=np.float32)
    texts = [r["text"] for r in cv_rows]
    langs = np.array([r["lang"] for r in cv_rows])
    splits = np.array([r["split"] for r in cv_rows])
    soft = None
    if args.teacher:
        soft, teacher_p = teacher_probs(args.teacher, cv_rows, args.temperature)
        print(
            f"teacher on CV rows: {np.mean((teacher_p >= 0.5) == y):.4f}"
            " (in-sample if it was trained on them)"
        )
    static = Static()
    t0 = time.time()
    ids = static.ids(texts)
    mean_emb = static.mean(ids)
    print(f"tokenized + pooled in {time.time() - t0:.1f}s, dim {mean_emb.shape[1]}")

    scores: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))

    def record(name, val, probs):
        hit = (probs >= 0.5) == y[val]
        scores[name]["all"].append(hit.mean())
        scores[name]["other"].append(hit[langs[val] != "en"].mean())

    modes = ["hard"] + (["soft"] if soft is not None else [])
    for fold in args.folds:
        tr, val = np.where(splits != fold)[0], np.where(splits == fold)[0]
        t0 = time.time()
        vec = tfidf()
        x_tr = vec.fit_transform([texts[i] for i in tr])
        x_val = vec.transform([texts[i] for i in val])
        if "tfidf_svc" not in args.skip:
            svc = LinearSVC(C=0.5).fit(x_tr, y[tr])
            record("tfidf_svc hard", val, (svc.decision_function(x_val) > 0) * 1.0)
        tr_ids = [ids[i] for i in tr]
        val_ids = [ids[i] for i in val]
        for mode in modes:
            target = y[tr] if mode == "hard" else soft[tr]
            alpha = 1.0 if mode == "hard" else args.alpha
            lr = soft_fit(
                LogisticRegression(C=10, max_iter=2000), x_tr, target, alpha, y[tr]
            )
            p_lr = lr.predict_proba(x_val)[:, 1]
            record(f"tfidf_lr {mode}", val, p_lr)
            if "static_lr" not in args.skip:
                slr = soft_fit(
                    LogisticRegression(C=10, max_iter=3000),
                    mean_emb[tr],
                    target,
                    alpha,
                    y[tr],
                )
                record(f"static_lr {mode}", val, slr.predict_proba(mean_emb[val])[:, 1])
            if "static_bag" not in args.skip:
                bag = train_bag(static.emb, tr_ids, y[tr], target, alpha, args.epochs)
                p_bag = predict_bag(bag, val_ids)
                record(f"static_bag {mode}", val, p_bag)
                record(f"blend {mode}", val, (p_lr + p_bag) / 2)
        print(f"fold {fold} done in {time.time() - t0:.0f}s", flush=True)
        for name, s in scores.items():
            print(
                f"  {name:<18} {np.mean(s['all']):.4f}  other {np.mean(s['other']):.4f}"
            )

    print("\nstudent             accuracy   std     other langs")
    for name, s in sorted(scores.items(), key=lambda kv: -np.mean(kv[1]["all"])):
        print(
            f"{name:<18}  {np.mean(s['all']):.4f}   {np.std(s['all']):.4f}  "
            f"{np.mean(s['other']):.4f}"
        )


if __name__ == "__main__":
    main()
