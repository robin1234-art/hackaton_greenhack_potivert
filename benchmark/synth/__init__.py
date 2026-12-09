"""Synthetic training prompts for v2, derived from the training set.

Pipeline (heavy steps on a Kaggle GPU, see notebooks/kaggle_synth.ipynb):

1. select    : which real prompts to translate, into which language
2. translate : forward translation (NLLB), then back translation for checking
3. variants  : romanized Hindi/Arabic, traditional Chinese, code-switching
4. filter    : language, length, repetition, refusals, round trip, duplicates,
               and optionally the teacher

Every synthetic row keeps source_id, the id of the real prompt it comes from,
and inherits its label and its split (benchmark.data.load_synthetic).
"""
