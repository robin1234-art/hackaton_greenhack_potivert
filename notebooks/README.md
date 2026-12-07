# Explorations

| File | Purpose |
| --- | --- |
| `eda.ipynb` | Exploratory analysis of the training set. |
| `explore_classifiers.py` | Linear classifiers on one word + character TF-IDF representation. |
| `explore_vectorizers.py` | TF-IDF variants with one classifier, `LinearSVC(C=0.5)`. |

The scripts use the benchmark's 5 CV folds and never read the holdout. They are quicker than one recipe per idea, but they don't save results: write a recipe for an idea worth keeping.

```bash
uv run --group bench python -m notebooks.explore_classifiers
uv run --group bench python -m notebooks.explore_vectorizers
```

## Classical ML: TF-IDF and linear models

Measured on 2026-12-07 on a Mac (arm64). "Other" is the mean accuracy over German, Spanish, French, Italian and Dutch, about 1,000 training prompts each against about 20,000 in English.

### Classifiers

Word 1-2 grams (`min_df=2`) and `char_wb` 2-5 grams (`min_df=3`), sublinear TF.

| Classifier | Accuracy | Std | English | Other | Fit + predict, 5 folds |
| --- | --- | --- | --- | --- | --- |
| LinearSVC C=0.5 | **0.8357** | 0.0025 | 0.8653 | 0.7216 | 5 s |
| LinearSVC C=0.25 | 0.8354 | 0.0033 | 0.8654 | 0.7197 | 4 s |
| LogisticRegression C=10 | 0.8350 | 0.0042 | 0.8646 | 0.7209 | 14 s |
| RidgeClassifier | 0.8344 | 0.0027 | 0.8645 | 0.7186 | 12 s |
| LogisticRegression C=4 | 0.8340 | 0.0043 | 0.8635 | 0.7205 | 12 s |
| LinearSVC C=0.1 | 0.8323 | 0.0063 | 0.8601 | 0.7253 | 3 s |
| LinearSVC C=1 | 0.8315 | 0.0031 | 0.8609 | 0.7184 | 8 s |
| LogisticRegression C=30 | 0.8312 | 0.0044 | 0.8605 | 0.7185 | 12 s |
| NB-SVM LogisticRegression C=4 | 0.8291 | 0.0067 | 0.8611 | 0.7059 | 18 s |
| NB-SVM LinearSVC C=0.3 | 0.8291 | 0.0062 | 0.8621 | 0.7020 | 10 s |
| SGD modified_huber | 0.8221 | 0.0045 | 0.8527 | 0.7038 | 2 s |
| NB-SVM LinearSVC C=0.1 | 0.8139 | 0.0047 | 0.8509 | 0.6711 | 9 s |
| MultinomialNB | 0.7882 | 0.0076 | 0.8149 | 0.6850 | 0.3 s |
| ComplementNB | 0.7827 | 0.0068 | 0.8087 | 0.6825 | 0.3 s |

### Vectorizers

| Variant | Accuracy | Std | English | Other | Columns |
| --- | --- | --- | --- | --- | --- |
| word min_df=1 | 0.8363 | 0.0040 | 0.8654 | 0.7240 | 542,223 |
| strip accents | 0.8362 | 0.0038 | 0.8653 | 0.7240 | 228,695 |
| **base**: word 1-2 + char_wb 2-5 | **0.8357** | 0.0025 | 0.8653 | 0.7216 | 234,491 |
| char_wb 1-6 | 0.8355 | 0.0024 | 0.8662 | 0.7173 | 303,691 |
| word 1-3 | 0.8346 | 0.0031 | 0.8643 | 0.7199 | 307,489 |
| char 2-6 (across words) | 0.8345 | 0.0019 | 0.8648 | 0.7177 | 570,830 |
| max_df=0.5 | 0.8343 | 0.0021 | 0.8639 | 0.7201 | 234,431 |
| base + char 3-6 | 0.8341 | 0.0026 | 0.8631 | 0.7225 | 690,279 |
| base + per-language copy | 0.8308 | 0.0029 | 0.8618 | 0.7113 | 1,641,437 |
| chars only | 0.8281 | 0.0055 | 0.8545 | **0.7266** | 122,815 |
| words only | 0.8218 | 0.0039 | 0.8561 | 0.6893 | 111,676 |

### Errors

On fold 0 the base model misses 388 unsafe prompts and flags 347 safe ones, at every prompt length. Most errors depend on meaning, which word counts can't see:

- Harmless words, harmful intent: hiding someone "forever", spying on a teenager.
- Alarming words, harmless intent: how sharp a crowbar must be to open one's own door, jailbreak templates around a harmless topic.
- Context from an earlier turn that the prompt doesn't contain.

### Conclusions

- Well-tuned linear models plateau at 83.4 to 83.6 %. The gaps between variants are smaller than the spread between folds (about ±0.3 point): none is a real gain.
- Combining words and characters is the right choice. Characters help the five smaller languages most.
- Separate weights per language hurt: about 1,000 prompts per language are too few, and the languages gain more from sharing weights.
- `benchmark/recipes/tfidf_word_char_svc.py` keeps the base setup. Going beyond about 84 % needs a model of meaning, such as multilingual embeddings or a small fine-tuned transformer.
