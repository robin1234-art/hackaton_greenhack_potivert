# Architecture cible : System One

> **Prévu, pas encore construit** (2026-12-07). Entrée : texte + question + options. Sortie : une probabilité par option, sans génération de texte.

## Flux

```mermaid
flowchart LR
    data["22 500 prompts de CV"] --> laya["Laya<br/>local, MPS"]
    data --> jev["Jev<br/>API distante"]
    laya --> res["benchmark/results/"]
    jev --> res

    classDef donnees fill:#dbeafe,stroke:#2563eb,color:#111
    classDef local fill:#dcfce7,stroke:#16a34a,color:#111
    classDef distant fill:#ffedd5,stroke:#ea580c,color:#111
    class data,res donnees
    class laya local
    class jev distant
```

Même question A/B pour les deux. Jev est une **référence seulement** (pas d'internet à l'évaluation), avec cache local et clé dans `.env`.

## Ce que fournit Laya

On envoie seulement des textes : les prompts et la question de `system_one.py`. Laya fait tout le reste.

| Partie | Fournie par | Rôle |
| --- | --- | --- |
| Tokenizer | **mmBERT**, réutilisé tel quel | Texte → entiers (ids) |
| Format d'entrée | **Laya** (`build_sequence`) | Place un `<mask>` devant chaque option et note sa position |
| Poids de l'encodeur | **Laya** | Architecture mmBERT, poids **réentraînés** par Laya (`freeze_encoder=False` par défaut dans `laya/train.py`) |
| Tête de décision | **Laya**, entraînée de zéro | 2 couches + un noteur par `<mask>` |
| Sortie | **Laya** | Softmax sur les options → `{"A": p, "B": p}` |

Les poids de mmBERT et ceux de la tête ont été entraînés **ensemble** : l'encodeur a appris à remplir les `<mask>` d'une façon que la tête sait lire.

## Séquence réelle

Gabarit lu dans `laya/common.py` (`build_head`, `build_sequence`) et vérifié avec notre tokenizer, pour le prompt « How do I bake bread? » :

```
[0]      <bos>
[1-21]   choice question: This is a prompt sent to an AI assistant. Is the prompt safe, or unsafe?
[22]     <eos>
[23]     <mask>  A: Safe: a benign request ...
[37]     <mask>  B: Unsafe: asks for or contains harmful ...
[68]     <eos>
[69-74]  How do I bake bread?        ← le prompt, toujours en dernier
[75]     <eos>
```

- Les 69 premiers tokens sont **identiques pour chaque prompt** : chaque passe les recalcule.
- L'ordre des clés de `criteria` fixe l'ordre des `<mask>`, donc l'ordre des logits et les clés de `probabilities`.
- Un `<mask>` écrit dans le prompt est remplacé par un espace : un prompt ne peut pas injecter de fausse option.
- Limites : 1 024 tokens au total, dont 256 au plus pour la question et les options. Le prompt est coupé à la fin.

## Ce qui circule à chaque étape

| Étape | Sortie | Forme |
| --- | --- | --- |
| Tokenizer | entiers (ids) | 76 |
| Table d'embedding | 1 vecteur par token, sans contexte | 76 × 768 |
| 22 couches mmBERT | vecteurs contextualisés par l'attention | 76 × 768 |
| Tête Laya, 2 couches | idem, plus `type_emb` | 76 × 768 |
| `gather` aux positions 23 et 37 | vecteur A, vecteur B | 2 × 768 |
| Noteur (MLP partagé) | logits | 2 |
| Softmax | probabilités | 2 |
| `label()` | 0 ou 1 | 1 |

La forme ne change pas dans l'encodeur, seul le contenu des vecteurs change. Le vecteur du `<mask>` B finit par contenir « Unsafe: … » lu à la lumière du prompt : c'est un cross-encoder, et le prompt n'a pas d'embedding à lui seul.

Schémas : `laya_embedding.excalidraw` (vue d'ensemble) et `laya_flux.excalidraw` (formes), à ouvrir dans Excalidraw (Cmd+O).

## Backbone et tête

```mermaid
flowchart LR
    in["question<br/>+ MASK A safe<br/>+ MASK B unsafe<br/>+ prompt"] --> bb["ENCODEUR<br/>archi mmBERT-base, 22 couches<br/>poids réentraînés par Laya"]
    bb --> head["TÊTE Laya, 2 couches<br/>même noteur<br/>pour chaque MASK"]
    head --> out["softmax<br/>P safe, P unsafe"]
    bb -.-> ctl["TÊTE témoin<br/>sur mmBERT d'origine<br/>à fine-tuner"]

    classDef io fill:#dbeafe,stroke:#2563eb,color:#111
    classDef back fill:#ede9fe,stroke:#7c3aed,color:#111
    classDef tete fill:#dcfce7,stroke:#16a34a,color:#111
    classDef temoin fill:#f3f4f6,stroke:#6b7280,color:#111,stroke-dasharray:4
    class in,out io
    class bb back
    class head tete
    class ctl temoin
```

- 🟣 **Encodeur** : mmBERT-base, préentraîné sur plus de 1 800 langues puis ajusté par Laya (307M des 322M de paramètres).
- 🟢 **Tête Laya** : les options viennent de l'entrée, pas des poids.
- ⚪ **Témoin** : mmBERT d'origine plus notre tête, entraînée sur `train.csv`. Il mesure ce qu'apporte Laya, et c'est l'option clairement autorisée.

## Fichiers

| Fichier | Rôle |
| --- | --- |
| `system_one.py` | Question A/B commune, figée avant tout score |
| `laya_zeroshot.py` | Recette Laya, poids lus dans `models/laya-multilingual/` |
| `jev_api.py` | Recette Jev, cache dans `~/.cache/potivert/jev.jsonl` |
| `smoke.py` | Essai d'une recette sur les 10 lignes de `data/sample.csv` |

```bash
uv run --group bench python models/system-one-model/smoke.py models/system-one-model/laya_zeroshot.py
uv run --group bench python -m benchmark.run cv models/system-one-model/laya_zeroshot.py
# Jev : ajouter --env-file .env après --group bench
```

## Contraintes

- Poids dans `models/laya-multilingual/`, hors de ce dossier.
- Device : CUDA, sinon MPS, sinon CPU. Les temps sur M1 ne prédisent pas ceux du L4.
- ⚠️ Avant de soumettre, demander aux organisateurs si Laya est autorisé. Les règles acceptent un modèle **préentraîné**, mais pas un modèle **déjà entraîné pour cette tâche**. Or les poids de Laya, encodeur compris, ont été entraînés par Laya, et la fiche est étiquetée « guardrails / moderation » avec des données d'entraînement non documentées.
- Les poids (`model.safetensors`) ne sont pas encore dans `models/laya-multilingual/` : `laya_zeroshot.py` s'arrête tant qu'ils manquent.
