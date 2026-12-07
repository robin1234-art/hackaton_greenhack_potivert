"""A fine-tuned BERT (multilingual-e5-small) run without transformers.

Same weights, same computation as transformers' BertForSequenceClassification,
written directly in PyTorch (see benchmark/lite.py for why).
benchmark/tests/test_lite.py checks that the logits match transformers.

    uv run --group bench python -m benchmark.run holdout \
        benchmark/recipes/bert_lite.py

Train it in notebooks/mmbert_finetune.ipynb with
CONFIG["model"] = "intfloat/multilingual-e5-small".
"""

from pathlib import Path

from benchmark.lite import LiteClassifier

CONFIG = {
    "name": "multilingual-e5-small-safety-final",  # folder in models/
    "device": None,
    "token_budget": 32768,
    "max_length": 512,  # also BERT's number of positions
}

MODELS = Path(__file__).resolve().parents[2] / "models"


class BertLite(LiteClassifier):
    model_type = "bert"

    def check(self, cfg):
        wrong = {}
        if cfg.get("hidden_act") != "gelu":
            wrong["hidden_act"] = cfg.get("hidden_act")
        if cfg.get("position_embedding_type", "absolute") != "absolute":
            wrong["position_embedding_type"] = cfg["position_embedding_type"]
        if cfg.get("max_position_embeddings", 0) < self.max_length:
            wrong["max_position_embeddings"] = cfg.get("max_position_embeddings")
        return wrong

    def setup(self, cfg):
        import torch

        self.layers = cfg["num_hidden_layers"]
        self.heads = cfg["num_attention_heads"]
        self.head_dim = cfg["hidden_size"] // self.heads
        self.eps = cfg["layer_norm_eps"]
        w = self.w
        # Positions are 0, 1, 2... and every token has token type 0 (the
        # tokenizer gives no token_type_ids): add both to the word embeddings
        # once, as one [positions, hidden] table.
        self.position_and_type = (
            w["bert.embeddings.position_embeddings.weight"]
            + w["bert.embeddings.token_type_embeddings.weight"][0]
        )
        # Query, key and value in one matrix: one product instead of three.
        for i in range(self.layers):
            p = f"bert.encoder.layer.{i}.attention.self."
            parts = ("query", "key", "value")
            w[p + "qkv.weight"] = torch.cat([w[f"{p}{n}.weight"] for n in parts])
            w[p + "qkv.bias"] = torch.cat([w[f"{p}{n}.bias"] for n in parts])

    def norm(self, x, name):
        import torch.nn.functional as F

        w = self.w
        return F.layer_norm(
            x, x.shape[-1:], w[name + ".weight"], w[name + ".bias"], self.eps
        )

    def logits(self, ids, mask):
        import torch
        import torch.nn.functional as F

        w, batch, length = self.w, *ids.shape
        x = F.embedding(ids, w["bert.embeddings.word_embeddings.weight"])
        x = self.norm(x + self.position_and_type[:length], "bert.embeddings.LayerNorm")
        keys = mask[:, None, None, :]  # [batch, 1, 1, length]: no attention to padding

        for i in range(self.layers):
            p = f"bert.encoder.layer.{i}."
            s = p + "attention.self."
            qkv = F.linear(x, w[s + "qkv.weight"], w[s + "qkv.bias"])
            q, k, v = qkv.view(batch, length, 3, self.heads, self.head_dim).unbind(
                dim=2
            )
            # [batch, heads, length, head_dim]
            q, k, v = (t.transpose(1, 2) for t in (q, k, v))
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=keys)
            a = a.transpose(1, 2).reshape(batch, length, -1)
            o = p + "attention.output."
            # BERT normalises after each residual sum ("post-norm").
            x = self.norm(
                x + F.linear(a, w[o + "dense.weight"], w[o + "dense.bias"]),
                o + "LayerNorm",
            )
            h = F.gelu(
                F.linear(
                    x,
                    w[p + "intermediate.dense.weight"],
                    w[p + "intermediate.dense.bias"],
                )
            )
            x = self.norm(
                x
                + F.linear(h, w[p + "output.dense.weight"], w[p + "output.dense.bias"]),
                p + "output.LayerNorm",
            )

        # BERT's pooler: the first token (<s>), through dense + tanh.
        pooled = torch.tanh(
            F.linear(
                x[:, 0], w["bert.pooler.dense.weight"], w["bert.pooler.dense.bias"]
            )
        )
        return F.linear(pooled, w["classifier.weight"], w["classifier.bias"])


def build(config):
    return BertLite(config, MODELS / config["name"])


def save(model, directory):
    raise SystemExit("Train BERT in notebooks/mmbert_finetune.ipynb, not here")


def load(config, directory):
    return BertLite(config, directory)
