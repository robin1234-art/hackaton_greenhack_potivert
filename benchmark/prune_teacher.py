"""Cut a ModernBERT / mmBERT teacher down to a few of its layers.

The student keeps the teacher's embeddings, classifier and the chosen layers
(each with its own attention type, global or sliding window), then is trained
again with benchmark.teacher --distill. Starting from the teacher's own weights
usually beats starting from a small generic encoder.

    uv run --group bench python -m benchmark.prune_teacher \
        --teacher data/teacher_mmbert --layers 0 4 8 12 16 21 \\
        --out data/students/mmbert_l6
"""

import argparse
import copy

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--teacher", required=True)
    parser.add_argument("--layers", nargs="+", type=int, required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if args.layers[0] != 0:
        raise SystemExit("keep layer 0: it is the only one without an attention norm")

    teacher = AutoModelForSequenceClassification.from_pretrained(
        args.teacher, dtype=torch.float32
    )
    config = copy.deepcopy(teacher.config)
    config.num_hidden_layers = len(args.layers)
    config.layer_types = [teacher.config.layer_types[i] for i in args.layers]
    student = AutoModelForSequenceClassification.from_config(config)

    state = teacher.state_dict()
    new_state = {}
    for key in student.state_dict():
        if key.startswith("model.layers."):
            _, _, idx, rest = key.split(".", 3)
            new_state[key] = state[f"model.layers.{args.layers[int(idx)]}.{rest}"]
        else:
            new_state[key] = state[key]
    student.load_state_dict(new_state)
    student.save_pretrained(args.out)
    AutoTokenizer.from_pretrained(args.teacher).save_pretrained(args.out)
    kept = sum(p.numel() for n, p in student.named_parameters() if "layers." in n)
    print(
        f"{len(args.layers)} layers {config.layer_types}, {kept / 1e6:.1f}M in layers"
    )


if __name__ == "__main__":
    main()
