"""The fine-tuned mmBERT of mmbert_finetuned.py, run without transformers.

Same weights, same computation as transformers' ModernBertForSequenceClassification,
written directly in PyTorch. Importing transformers costs ~1.6 s locally
(~3 s on the evaluation machine), mostly for code inference never runs
(torch._dynamo, torch.distributed, scipy...): only torch, safetensors and
tokenizers are imported here. benchmark/tests/test_mmbert_lite.py checks that
the logits match transformers.

    uv run --group bench python -m benchmark.run holdout \
        benchmark/recipes/mmbert_lite.py

Training stays in notebooks/mmbert_finetune.ipynb, with transformers.
"""

import json
from pathlib import Path

from benchmark.recipes.mmbert_finetuned import micro_batches

CONFIG = {
    "name": "mmbert-small-safety",  # folder in models/, written by the notebook
    "device": None,
    "token_budget": 32768,
    "max_length": 512,
}

MODELS = Path(__file__).resolve().parents[2] / "models"

# What this file implements. Any other value in config.json would be computed
# wrongly without an error, so it is refused instead.
SUPPORTED = {
    "model_type": "modernbert",
    "hidden_activation": "gelu",
    "classifier_activation": "gelu",
    "attention_bias": False,
    "mlp_bias": False,
    "norm_bias": False,
    "classifier_bias": False,
}


def rotate_half(x):
    import torch

    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


class ModernBertLite:
    def __init__(self, config, directory):
        directory = Path(directory)
        weights = directory / "model.safetensors"
        if not weights.is_file():
            raise SystemExit(f"{weights} not found: download the model first")
        # Imported here: importing torch costs measurable energy and time.
        import torch
        from safetensors.torch import load_file
        from tokenizers import Tokenizer

        cfg = json.loads((directory / "config.json").read_text())
        wrong = {k: cfg.get(k) for k, v in SUPPORTED.items() if cfg.get(k) != v}
        if wrong or cfg["classifier_pooling"] not in ("mean", "cls"):
            raise SystemExit(f"mmbert_lite does not implement this config: {wrong}")

        if config["device"]:
            self.device = torch.device(config["device"])
        elif torch.cuda.is_available():
            self.device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            self.device = torch.device("mps")
        else:
            self.device = torch.device("cpu")
        # fp16 on the GPU (half the memory traffic); fp32 elsewhere, where fp16 is slow.
        self.dtype = torch.float16 if self.device.type == "cuda" else torch.float32

        self.budget = config["token_budget"]
        self.max_length = config["max_length"]
        self.tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        self.tokenizer.no_padding()  # micro_batches pads, per group
        self.tokenizer.enable_truncation(self.max_length)  # tokenizer.json says 8192
        self.pad_id = cfg["pad_token_id"]

        # Straight to the device: no model to build, no CPU copy of the weights.
        w = load_file(weights, device=str(self.device))
        self.w = {k: v.to(self.dtype) for k, v in w.items()}

        self.heads = cfg["num_attention_heads"]
        self.head_dim = cfg["hidden_size"] // self.heads
        self.eps = cfg["norm_eps"]
        self.pooling = cfg["classifier_pooling"]
        self.layer_types = cfg["layer_types"]
        # transformers: sliding_window = local_attention // 2, and a token sees
        # every token at distance <= sliding_window.
        self.window = cfg["local_attention"] // 2

        # Rotary embeddings, computed once for every position up to max_length
        # (as transformers does: float32, then cast to the model's dtype).
        positions = torch.arange(self.max_length, device=self.device).float()
        steps = torch.arange(0, self.head_dim, 2, device=self.device).float()
        self.rope = {}
        for kind in set(self.layer_types):
            theta = cfg["rope_parameters"][kind]["rope_theta"]
            freqs = positions[:, None] / (theta ** (steps / self.head_dim))[None, :]
            emb = torch.cat((freqs, freqs), dim=-1)
            self.rope[kind] = (emb.cos().to(self.dtype), emb.sin().to(self.dtype))
        print(f"mmbert-lite on {self.device} ({self.dtype})", flush=True)

    def norm(self, x, name):
        import torch.nn.functional as F

        return F.layer_norm(x, x.shape[-1:], self.w[name], None, self.eps)

    def logits(self, ids, mask):
        """ids: [batch, length] token ids; mask: same shape, False on padding."""
        import torch
        import torch.nn.functional as F

        w, batch, length = self.w, *ids.shape
        x = self.norm(
            F.embedding(ids, w["model.embeddings.tok_embeddings.weight"]),
            "model.embeddings.norm.weight",
        )
        position = torch.arange(length, device=ids.device)
        near = (position[:, None] - position[None, :]).abs() <= self.window
        keys = mask[:, None, None, :]  # [batch, 1, 1, length]: no attention to padding
        masks = {"full_attention": keys, "sliding_attention": keys & near}

        for i, kind in enumerate(self.layer_types):
            p = f"model.layers.{i}."
            # Layer 0 has no attn_norm: the embeddings were just normalised.
            h = x if i == 0 else self.norm(x, p + "attn_norm.weight")
            qkv = F.linear(h, w[p + "attn.Wqkv.weight"])
            q, k, v = qkv.view(batch, length, 3, self.heads, self.head_dim).unbind(
                dim=2
            )
            # [batch, heads, length, head_dim]
            q, k, v = (t.transpose(1, 2) for t in (q, k, v))
            cos, sin = (t[:length] for t in self.rope[kind])
            q = (q.float() * cos + rotate_half(q.float()) * sin).to(self.dtype)
            k = (k.float() * cos + rotate_half(k.float()) * sin).to(self.dtype)
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=masks[kind])
            a = a.transpose(1, 2).reshape(batch, length, -1)
            x = x + F.linear(a, w[p + "attn.Wo.weight"])

            h = self.norm(x, p + "mlp_norm.weight")
            inputs, gate = F.linear(h, w[p + "mlp.Wi.weight"]).chunk(2, dim=-1)
            x = x + F.linear(F.gelu(inputs) * gate, w[p + "mlp.Wo.weight"])

        x = self.norm(x, "model.final_norm.weight")
        if self.pooling == "mean":
            m = mask.unsqueeze(-1).to(x.dtype)
            pooled = (x * m).sum(dim=1) / m.sum(dim=1)
        else:
            pooled = x[:, 0]
        pooled = F.gelu(F.linear(pooled, w["head.dense.weight"]))
        pooled = self.norm(pooled, "head.norm.weight")
        return F.linear(pooled, w["classifier.weight"], w["classifier.bias"])

    def token_ids(self, texts):
        return [e.ids for e in self.tokenizer.encode_batch(list(texts))]

    def fit(self, texts, labels):
        # Holdout passes the whole CV part as training rows; a CV fold passes
        # only 4/5 of it, whose test rows the weights have already seen.
        from benchmark.data import load_rows

        if len(texts) != len(load_rows()[0]):
            raise SystemExit("mmbert_lite was trained on the CV folds: holdout only")
        return self

    def predict(self, texts):
        import torch

        ids = self.token_ids(texts)
        predictions = [0] * len(ids)
        with torch.inference_mode():
            for idx in micro_batches(ids, self.budget):
                width = max(len(ids[i]) for i in idx)
                batch = torch.full((len(idx), width), self.pad_id, dtype=torch.long)
                mask = torch.zeros((len(idx), width), dtype=torch.bool)
                for row, i in enumerate(idx):
                    batch[row, : len(ids[i])] = torch.tensor(ids[i])
                    mask[row, : len(ids[i])] = True
                logits = self.logits(batch.to(self.device), mask.to(self.device))
                labels = logits.argmax(-1).tolist()
                for i, label in zip(idx, labels, strict=True):
                    predictions[i] = label
        return predictions


def build(config):
    return ModernBertLite(config, MODELS / config["name"])


def save(model, directory):
    raise SystemExit("Train mmBERT in notebooks/mmbert_finetune.ipynb, not here")


def load(config, directory):
    return ModernBertLite(config, directory)
