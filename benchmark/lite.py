"""What the lite recipes share: run a fine-tuned encoder without transformers.

Importing transformers costs ~1.6 s locally (~3 s on the evaluation machine),
mostly for code inference never runs (torch._dynamo, torch.distributed,
scipy...). A lite recipe reads the same folder the notebook writes
(config.json, model.safetensors, tokenizer.json) and computes the same
forward pass directly in PyTorch, with the Rust tokenizers library. Each
subclass implements one architecture: `check`, `setup` and `logits`.
"""

import json
from pathlib import Path

from benchmark.recipes.mmbert_finetuned import micro_batches


class LiteClassifier:
    model_type = ""  # config.json's model_type this class implements

    def __init__(self, config, directory):
        directory = Path(directory)
        weights = directory / "model.safetensors"
        if not weights.is_file():
            raise SystemExit(f"{weights} not found: download the model first")
        # Imported here: importing torch costs measurable energy and time.
        import torch
        from safetensors.torch import load_file
        from tokenizers import Tokenizer

        self.budget = config["token_budget"]
        self.max_length = config["max_length"]
        cfg = json.loads((directory / "config.json").read_text())
        # Any value this file does not implement would be computed wrongly
        # without an error, so it is refused instead.
        wrong = self.check(cfg)
        if cfg.get("model_type") != self.model_type:
            wrong["model_type"] = cfg.get("model_type")
        if wrong:
            name = type(self).__name__
            raise SystemExit(f"{name} does not implement this config: {wrong}")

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

        self.tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        self.tokenizer.no_padding()  # predict pads, per group of similar lengths
        self.tokenizer.enable_truncation(self.max_length)
        # From the tokenizer, not config.json: e5's config says 0, which is
        # <s> for its XLM-R tokenizer (<pad> is 1).
        special = json.loads((directory / "tokenizer_config.json").read_text())
        self.pad_id = self.tokenizer.token_to_id(special["pad_token"])

        # Straight to the device: no model to build, no CPU copy of the weights.
        w = load_file(weights, device=str(self.device))
        self.w = {k: v.to(self.dtype) for k, v in w.items()}
        self.setup(cfg)
        print(f"{type(self).__name__} on {self.device} ({self.dtype})", flush=True)

    def check(self, cfg):
        """Return the config values this class does not implement."""
        raise NotImplementedError

    def setup(self, cfg):
        """Precompute what the forward pass needs, from config.json."""
        raise NotImplementedError

    def logits(self, ids, mask):
        """ids: [batch, length] token ids; mask: same shape, False on padding."""
        raise NotImplementedError

    def token_ids(self, texts):
        return [e.ids for e in self.tokenizer.encode_batch(list(texts))]

    def fit(self, texts, labels):
        # Holdout passes the whole CV part as training rows; a CV fold passes
        # only 4/5 of it, whose test rows the weights may have seen.
        from benchmark.data import load_rows

        if len(texts) != len(load_rows()[0]):
            raise SystemExit("lite recipes load notebook-trained weights: holdout only")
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
