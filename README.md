# Détection d'anomalies cardiaques à partir de signaux PCG

Projet de semestre, M2 Ingénierie en Intelligence Artificielle (Paris 8).

Objectif : classer un enregistrement de son cardiaque (phonocardiogramme, PCG) en **normal** ou **anormal**,
avec un modèle **léger dès la conception**, puis **compressé** (quantification, pruning, distillation)
pour tourner en **quasi temps réel** sur une cible embarquée à faibles ressources (type montre connectée,
microcontrôleur ARM Cortex-M, ESP32).

Jeu de données : [PhysioNet/CinC Challenge 2016](https://physionet.org/content/challenge-2016/1.0.0/).
Métrique principale : **MAcc = (Se + Sp) / 2**.

## Pipeline

```
Signal PCG (2 kHz)
  -> filtre passe-bande 25-400 Hz + rééchantillonnage 1 kHz
  -> fenêtres de 3 s (pas de 0,5 s)
  -> log-mel 32 bandes (trame 128 ms, pas 20 ms) => image 32 x ~150
  -> DS-CNN (convolutions depthwise separable, ~20-50k paramètres)
  -> proba "anormal" par fenêtre
  -> moyenne sur les fenêtres de l'enregistrement -> seuil -> normal / anormal
```

## Structure du dépôt

```
.
├── data/                  # données (non versionnées, voir plus bas)
├── notebooks/             # exploration et analyses
├── scripts/
│   └── download_data.py   # téléchargement du jeu PhysioNet 2016
├── src/
│   ├── config.py          # tous les hyperparamètres du pipeline
│   ├── data.py            # chargement des labels et des signaux
│   └── preprocessing.py   # filtrage, fenêtrage, log-mel
├── results/               # métriques, figures, modèles exportés
├── paper/                 # papier scientifique (IMRaD)
└── requirements.txt
```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate          # Windows : .venv\Scripts\activate
pip install -r requirements.txt
```

## Récupérer les données

```bash
python scripts/download_data.py
```

Le script télécharge les 6 sous-bases d'entraînement (`training-a` à `training-f`, environ 3 240 enregistrements)
et les annotations de qualité, puis crée `data/labels.csv` avec une ligne par enregistrement :
`record, subset, label (1 = anormal, 0 = normal), quality (1 = exploitable, 0 = incertain)`.

## Reproductibilité

- Toutes les fenêtres d'un même enregistrement restent dans le même split (pas de fuite de données).
- Les enregistrements de qualité "incertaine" sont écartés.
- Graines aléatoires fixées dans `src/config.py`.

## Avancement

- [x] Squelette du dépôt, téléchargement des données
- [ ] Exploration des données
- [ ] Baseline classique (MFCC + SVM)
- [ ] Modèle léger DS-CNN (float32)
- [ ] Modèle "teacher" plus gros (pour la distillation)
- [ ] Compression : quantification int8, pruning, distillation
- [ ] Export TFLite Micro et mesures (taille, RAM, latence)
- [ ] Papier et présentation
