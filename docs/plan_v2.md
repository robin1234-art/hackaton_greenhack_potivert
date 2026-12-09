# Plan v2 : classifieur de sécurité multilingue (12 langues)

Objectif : obtenir le meilleur **score de classement = accuracy × (1 − GWP / GWP_ref)** sur le classement `llm-safety/v2`, en partant de la chaîne v1 (teacher mmBERT-base → étudiant mmBERT-small distillé, 0,906 sur le fold 0 à 256 tokens).

Hypothèses de départ :

- Train v2 : 26 700 prompts = les 25 000 du v1 (en, de, es, fr, it, nl) + ~1 700 nouveaux (zh, ja, ko, th, ar, hi), équilibrés safe/unsafe.
- Test v2 : 20 000 prompts, **avec une répartition des langues qui peut différer de celle du train**. Les nouvelles langues peuvent donc y peser bien plus que 6 %.
- Données synthétiques autorisées pour la v2 (confirmé par les organisateurs sur Slack). Modèles déjà entraînés pour la sécurité ou la modération : toujours interdits, y compris pour générer ou étiqueter les données.
- Même GWP_ref qu'en v1 pour un test presque deux fois plus grand : chaque milliseconde par prompt compte davantage.

---

## État au 2026-12-09

- `data/train_v2.csv` téléchargé. Il contient les 25 000 prompts v1 **renumérotés** (mêmes textes, mêmes labels, ids différents) + 1 700 nouveaux.
- Nouveaux prompts : zh 501, ko 500, ja 249, th 250, ar 100, hi 100, tous équilibrés safe/unsafe. Quelques prompts mélangent du latin avec une écriture v2 : ils sont rattachés à la langue de cette écriture.
- Splits v2 (`BENCH_DATASET=v2 python -m benchmark.make_splits`) : les lignes v1 gardent leur split v1, les nouvelles ont 10 % en holdout et 5 folds équilibrés (ar et hi : 18 par fold, 10 en holdout).
- **Baseline zéro-shot** (étudiant v1 `mmbert_small_kd_256_fp16`, sur les 1 700 nouveaux prompts, jamais vus) : **0,818** au global, macro 0,814. Détail : ja 0,876, zh 0,842, ar 0,820, th 0,800, ko 0,784, hi 0,760. Le modèle prédit trop peu « unsafe » (38–47 % au lieu de 50 %).
- Longueur en tokens mmBERT : médiane de 30 à 61 tokens selon la langue ; 6–12 % des prompts dépassent 256 tokens, 13–26 % dépassent 128.
- Chaîne synthétique prête : `benchmark/synth/` (select, translate, filter, variants) et `notebooks/kaggle_synth.ipynb`. Le teacher accepte `--extra` (synthétique) et `--repeat-lang`, et `teacher_scores` accepte `--extra`.

---

## Phase 0 : récupérer et comprendre les données (½ journée)

1. Télécharger le vrai v2 **à côté** du v1, sans écraser `data/train.csv`. Le hash de ce fichier est figé dans `benchmark/splits.meta.json`.
   ```bash
   curl -fL -o data/train_v2.csv https://greenaihack-datasets.s3.fr-par.scw.cloud/llm-safety/v2/train.csv
   ```
   Supprimer `data/train2.csv`, qui est une copie exacte du v1.
2. Vérifier que les 25 000 prompts du v1 sont bien inclus (jointure sur `id` et `text`) et isoler les ~1 700 nouveaux.
3. EDA sur les nouveaux prompts (étendre `notebooks/eda.ipynb`) :
   - nombre de prompts par langue × label ;
   - longueur en caractères et **en tokens mmBERT** par langue (CJK, thaï et hindi coûtent plus de tokens par prompt) ;
   - écritures mixtes (hindi romanisé, mélange anglais/langue locale, chiffres arabes) ;
   - catégories de contenu unsafe, pour vérifier qu'elles recoupent celles du v1.
4. Mesurer le modèle v1 actuel (`mmbert_small_kd_256_fp16`) **tel quel** sur les nouveaux prompts : c'est la baseline zéro-effort du transfert multilingue.

**Livrable** : un tableau langue × label × longueur et l'accuracy de la baseline par langue.

---

## Phase 1 : protocole de validation v2 (½ journée)

C'est le plus important : sans validation fiable, impossible de savoir si les données synthétiques aident.

1. Rendre `benchmark/data.py` paramétrable par jeu de données, avec une variable `GREENAIHACK_BENCH_DATASET=v1|v2` qui choisit le CSV, `splits*.csv` et `splits*.meta.json`. Le défaut reste v1 pour ne rien casser.
2. Créer `benchmark/splits_v2.csv` et `splits_v2.meta.json` avec `make_splits.py` étendu :
   - `LANGUAGES` passe à 12 langues pour py3langid ;
   - même stratification label × langue et mêmes groupes de quasi-doublons ;
   - **les lignes v1 gardent exactement leur split v1** (même holdout, mêmes folds), pour rester comparables aux résultats v1 ; seules les nouvelles lignes sont réparties ;
   - attention : la similarité TF-IDF en char 5-grammes est peu adaptée au CJK ; passer en 2–3-grammes de caractères pour ces langues.
3. **Les validations et le holdout ne contiennent que des données réelles.** Un prompt synthétique n'est jamais évalué.
4. **Règle anti-fuite** : chaque prompt synthétique garde `source_id`, l'id du prompt réel dont il dérive. Il hérite du split de sa source, et n'est utilisé en entraînement que si sa source est dans les folds d'entraînement. Sinon, une traduction d'un prompt du holdout ferait gonfler le score.
5. Métriques suivies pour chaque expérience :
   - accuracy globale (proportions du train) ;
   - accuracy par langue ;
   - **accuracy macro sur les 12 langues** (simule un test où toutes les langues pèsent autant) : **c'est le critère principal de sélection** ;
   - accuracy de la pire langue ;
   - en complément : accuracy macro sur les 6 nouvelles langues seulement.

Les nouvelles langues ont peu d'exemples réels (~280 par langue, dont ~10 % en holdout). Les intervalles de confiance sont donc larges : toujours raisonner sur les 5 folds (prédictions out-of-fold), pas sur le fold 0 seul.

---

## Phase 2 : génération des données synthétiques (1 à 2 jours, GPU Kaggle)

Code dans `benchmark/synth/` (scripts) et `notebooks/kaggle_synth.ipynb` (exécution GPU). Sortie : `data/synth/*.csv` avec les colonnes `id, text, label, lang, source_id, method`, non commitées.

### 2.1 Traduction des prompts v1 vers les 6 nouvelles langues (priorité 1)

- **Modèle** : traducteur dédié, **NLLB-200** (`facebook/nllb-200-distilled-1.3B`, ou la version 3.3B si le temps GPU le permet), avec MADLAD-400-3B en alternative.
  - Pas de LLM « instruct » en premier choix : ils refusent ou édulcorent les prompts unsafe, ce qui casse le label hérité.
- **Sélection des sources** : échantillon stratifié label × langue source × longueur, en privilégiant l'anglais comme source (meilleure qualité de traduction), plus un peu de fr, de et es pour la diversité.
- **Volume** : 3 000 prompts par nouvelle langue au départ (18 000 au total), équilibrés safe/unsafe. L'ablation de la phase 4 fixera le bon volume.
- **Textes longs** : découper par phrase avant traduction (NLLB tronque vers 512 tokens), puis recoller.

### 2.2 Traduction des prompts réels nouvelles langues → autres nouvelles langues (priorité 2)

Les ~1 700 prompts réels ont le « style » du test v2. Les traduire (ex. ja → ko, ar → hi) produit des données proches de la distribution cible. Les re-traduire aussi vers les 6 langues v1 aide si le test mélange les langues autrement.

### 2.3 Variantes de surface (priorité 2, presque gratuit)

Le test peut contenir des écritures que le train ne couvre pas :

- hindi **romanisé** (translittération) et arabe romanisé ;
- **code-switching** : une phrase de la langue locale avec des mots-clés anglais, ou l'inverse ;
- variantes typographiques : caractères pleine chasse en CJK, chinois traditionnel vs simplifié (conversion OpenCC), absence de ponctuation.

### 2.4 Génération de nouveaux prompts par LLM (priorité 3, optionnel)

Un LLM multilingue ouvert (Qwen2.5-7B-Instruct ou Aya-Expanse-8B, **pas** un modèle de sécurité) génère :

- des **négatifs difficiles** : prompts safe au vocabulaire sensible (histoire des guerres, médecine, chimie scolaire, fiction policière), qui sont les faux positifs typiques ;
- des paraphrases de prompts unsafe du train, en few-shot sur des exemples réels.

Le label vient de la consigne de génération. Ces données sont donc plus bruitées : elles ne passent qu'après les filtres de la section 2.5, et seulement si l'ablation montre un gain.

### 2.5 Filtres qualité (obligatoires)

Appliqués dans l'ordre, avec un compteur des rejets par filtre et par langue :

1. **Langue** : py3langid (ou fastText lid.176) doit reconnaître la langue cible.
2. **Longueur** : ratio longueur cible / source dans une plage plausible par paire de langues ; rejeter les sorties vides ou répétitives (n-grammes répétés).
3. **Aller-retour** : retraduire vers la langue source et garder si chrF ≥ seuil (à calibrer, ~40). Cela attrape les contresens et les traductions qui adoucissent le contenu unsafe.
4. **Refus** : rejeter les sorties qui contiennent des formules de refus (« I can't », « 抱歉 », « لا أستطيع »…), surtout pour 2.4.
5. **Déduplication** : supprimer les doublons exacts et les quasi-doublons entre synthétique et réel.
6. **Cohérence avec le teacher** (après la phase 3, étape 1) : rejeter seulement les exemples où un teacher entraîné **sur données réelles** contredit le label avec une forte confiance (p > 0,95). Seuil volontairement lâche : on veut éliminer les erreurs de label, pas les exemples difficiles.

Contrôle manuel : relire 30 exemples par langue et par méthode (un membre de l'équipe ou un traducteur automatique inverse), et noter le taux d'erreur de label estimé.

---

## Phase 3 : modèles (2 jours, GPU Kaggle)

### 3.1 Teacher

1. **Teacher « réel »** : mmBERT-base sur v2 réel uniquement, avec les mêmes réglages que le teacher v1 (lr 3e-5, 2 époques, budget de 8 192 tokens par batch). Il sert de référence et de filtre 2.5-6.
2. **Teacher « augmenté »** : mmBERT-base sur v2 réel + synthétique filtré.
   - Échantillonnage par langue pour que chaque langue pèse au moins ~5 % des batches.
   - **Poids plus fort pour les exemples réels** des nouvelles langues (×2 à ×3) que pour les synthétiques.
3. Ajouter à `benchmark/teacher.py` une option `--extra data/synth/xxx.csv` qui respecte la règle anti-fuite (`source_id`) dans chaque fold.
4. Produire les scores out-of-fold sur **toutes** les lignes d'entraînement, réelles et synthétiques. Ce sont les soft labels de la distillation.
5. Option si le budget GPU le permet : teacher plus gros (XLM-R-large ou mDeBERTa-v3-base), seulement s'il dépasse nettement mmBERT-base en macro-accuracy. L'étudiant reste petit, donc la taille du teacher ne coûte rien à l'inférence.

### 3.2 Étudiant (le modèle soumis)

- mmBERT-small, distillé comme en v1 (`notebooks/kaggle_distill.ipynb`, recette `mmbert_small_kd`), sur réel + synthétique avec les soft labels du teacher augmenté.
- **Longueur maximale** : mesurer par langue la part des prompts tronqués à 128 et 256 tokens, et l'accuracy par langue à chaque longueur. La troncature touche plus le CJK et le thaï.
- Variantes plus légères à essayer si l'accuracy tient : mmBERT-small tronqué à 6 ou 8 couches (`data/students/mmbert_l6`, `mmbert_l8` existent déjà) et max_length 128.

### 3.3 Baselines bon marché (pour situer le compromis)

- `potion_multilingual` (embeddings statiques) + régression logistique : vérifier la couverture du vocabulaire en th, hi et ar.
- TF-IDF en **n-grammes de caractères** (1–4) + régression logistique. Les n-grammes de mots ne marchent pas en zh, ja et th, faute d'espaces entre les mots.

Elles servent de borne basse en GWP. Si l'une est à moins de ~2 points de l'étudiant, comparer leurs **scores de classement**, pas leurs accuracies.

---

## Phase 4 : ablations (en parallèle de la phase 3)

Toujours évaluer en macro-accuracy sur 12 langues, sur les 5 folds :

| # | Données d'entraînement | Question |
|---|---|---|
| A | v1 seul | Quel transfert zéro-shot vers les nouvelles langues ? |
| B | v2 réel | Que rapportent les ~1 700 vrais exemples ? |
| C | B + traductions 1k/langue | Le synthétique aide-t-il ? |
| D | B + traductions 3k/langue | Plus de volume ? |
| E | B + traductions 6k/langue | Saturation ? |
| F | meilleur de C–E + variantes 2.2/2.3 | Gain en robustesse ? |
| G | F + génération LLM 2.4 | Les négatifs difficiles valent-ils le bruit ? |
| H | meilleur sans filtre teacher (2.5-6) | Le filtre est-il utile ? |

Vérifier à chaque fois que **l'accuracy sur les 6 langues v1 ne baisse pas** : le synthétique ne doit pas dégrader le reste.

---

## Phase 5 : inférence et sobriété (½ journée)

Le test v2 fait 20 000 prompts : il faut tester le passage à l'échelle localement.

1. Construire un CSV de test local de 20 000 lignes **sans labels** (holdout réel + mélange de langues), uniquement pour mesurer le temps, avec une proportion volontairement plus forte de nouvelles langues.
2. Chronométrer `uv run --locked python my_eval.py` avec `HF_HUB_OFFLINE=1` et `GREENAIHACK_TEST_DATA` pointant vers ce CSV.
3. Leviers déjà en place : fp16, tri par longueur, budget de tokens par batch. À essayer :
   - `batch_tokens` plus grand sur L4 (16k–32k) ;
   - max_length 128 si l'écart d'accuracy est faible ;
   - moins de couches (L6/L8).
4. Choisir le modèle final sur le **score de classement estimé** : accuracy macro × (1 − GWP estimé / GWP_ref). Estimer le GWP à partir des résultats v1 déjà soumis, mis à l'échelle sur 20 000 prompts.

---

## Phase 6 : modèle final et soumission

1. Réentraîner teacher puis étudiant sur **toutes** les lignes réelles (CV + holdout) + synthétique (option `--final`), avec la configuration retenue.
2. Exporter en fp16 dans `models/<nom>_v2_fp16/` et vérifier `uv run --locked python my_eval.py` hors ligne.
3. Soumettre sur v2 avec `--dataset llm-safety/v2`, **après validation explicite de l'équipe** (commit, script, modèle, nom d'expérience), sans changer le dataset par défaut dans `greenaihack.json` sauf décision commune.
4. Comparer l'accuracy officielle à notre macro-accuracy pour estimer la répartition réelle des langues du test, et ajuster les poids par langue si besoin.

---

## Changements de code prévus

| Fichier | Changement |
|---|---|
| `benchmark/data.py` | Choix v1/v2 (CSV, splits, meta) ; chargement optionnel du synthétique avec `source_id` |
| `benchmark/make_splits.py` | 12 langues, splits v1 conservés, n-grammes adaptés au CJK, sortie `splits_v2.*` |
| `benchmark/synth/translate.py` | Traduction NLLB/MADLAD par lots, découpage en phrases |
| `benchmark/synth/variants.py` | Romanisation, code-switching, variantes typographiques |
| `benchmark/synth/filter.py` | Filtres 2.5 avec rapport des rejets |
| `benchmark/teacher.py` | `--extra`, poids par source et par langue, anti-fuite par fold |
| `notebooks/kaggle_synth.ipynb` | Génération sur GPU |
| `notebooks/kaggle_distill.ipynb` | Lecture du synthétique et des soft labels v2 |
| `benchmark/check.py` (ou nouveau) | Rapport par langue : macro, pire langue, nouvelles langues |

Aucune donnée (`data/train_v2.csv`, `data/synth/`) ni aucun poids n'est commité.

---

## Risques et parades

| Risque | Parade |
|---|---|
| Fuite holdout → synthétique, scores trop beaux | `source_id` + héritage du split (phase 1.4) |
| Traductions qui adoucissent l'unsafe → labels faux | NLLB plutôt qu'un LLM instruct, filtre aller-retour, filtre teacher, relecture manuelle |
| Le modèle apprend le « style traduction » et pas le contenu | Mélange de sources, poids plus fort pour le réel, validation sur réel uniquement |
| Répartition des langues du test inconnue | Sélection sur la macro-accuracy et la pire langue, pas sur l'accuracy globale |
| Troncature plus forte en CJK et thaï | Analyse par langue des longueurs en tokens (phase 3.2) |
| Coût d'inférence ×1,7 vs v1 | Étudiant compact, fp16, benchmark sur 20 000 lignes avant soumission |
| Régression sur les langues v1 | Suivi systématique de l'accuracy v1 dans chaque ablation |

---

## Ordre de marche résumé

1. Phase 0 + phase 1 (données, splits v2, baseline) : **bloquant pour tout le reste**.
2. Phase 2.1 (traductions) en parallèle de l'entraînement du teacher « réel » (3.1-1).
3. Filtres 2.5 → teacher augmenté → ablations C–E.
4. Variantes 2.2/2.3, puis génération 2.4 si le temps le permet → ablations F–H.
5. Distillation de l'étudiant, choix de la longueur et de la taille, benchmark d'inférence.
6. Modèle final, vérification hors ligne, validation de l'équipe, soumission v2.
