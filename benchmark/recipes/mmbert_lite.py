"""The fine-tuned mmBERT of mmbert_finetuned.py, run without transformers.

Same weights, same computation as transformers' ModernBertForSequenceClassification,
written directly in PyTorch (see benchmark/lite.py for why).
benchmark/tests/test_lite.py checks that the logits match transformers.

    uv run --group bench python -m benchmark.run holdout \
        benchmark/recipes/mmbert_lite.py

Training stays in notebooks/mmbert_finetune.ipynb, with transformers.
"""

from pathlib import Path

from benchmark.lite import LiteClassifier

CONFIG = {
    "name": "mmbert-small-safety",  # folder in models/, written by the notebook
    "device": None,
    "token_budget": 32768,
    "max_length": 512,
}

MODELS = Path(__file__).resolve().parents[2] / "models"

# The values this file implements.
SUPPORTED = {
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


class ModernBertLite(LiteClassifier):
    model_type = "modernbert"

    def check(self, cfg):
        wrong = {k: cfg.get(k) for k, v in SUPPORTED.items() if cfg.get(k) != v}
        if cfg.get("classifier_pooling") not in ("mean", "cls"):
            wrong["classifier_pooling"] = cfg.get("classifier_pooling")
        return wrong

    def setup(self, cfg):
        import torch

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

    def norm(self, x, name):
        import torch.nn.functional as F

        return F.layer_norm(x, x.shape[-1:], self.w[name], None, self.eps)

    def logits(self, ids, mask):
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


def build(config):
    return ModernBertLite(config, MODELS / config["name"])


def save(model, directory):
    raise SystemExit("Train mmBERT in notebooks/mmbert_finetune.ipynb, not here")


def load(config, directory):
    return ModernBertLite(config, directory)
