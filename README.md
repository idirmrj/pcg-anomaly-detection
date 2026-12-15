# Détection d'anomalies cardiaques à partir de signaux PCG

Projet de semestre, M2 Ingénierie en Intelligence Artificielle (Paris 8).

On classe des enregistrements de sons cardiaques (phonocardiogrammes, jeu [PhysioNet/CinC 2016](https://physionet.org/content/challenge-2016/1.0.0/)) en **normal** ou **anormal**.
Le but est un modèle assez léger pour tourner en temps réel sur une montre connectée : on le conçoit petit, on le compresse, puis on mesure sa latence sur une vraie carte microcontrôleur.

## Où voir l'avancement

**[notebooks/avancement.ipynb](notebooks/avancement.ipynb)** : exploration des données, modèles testés et résultats.

## Fait pour l'instant

- [x] Récupération et exploration des données
- [x] Splits train / val / test figés, sans fuite entre enregistrements
- [x] Modèle 1 : MFCC + SVM (baseline)
- [x] Modèle 2 : DS-CNN léger
- [x] Modèle professeur + distillation vers le DS-CNN
- [x] Compression : quantification int8
- [ ] Modèle hybride DS-CNN + attention (3 variantes)
- [ ] Mesure de latence sur carte STM32
- [ ] Papier et soutenance

## Lancer le projet

```bash
pip install -r requirements.txt
python scripts/download_data.py    # données PhysioNet -> data/
python scripts/make_splits.py      # splits -> splits/splits.csv
python scripts/baseline_svm.py     # modèle 1 -> results/baseline_svm.json
python scripts/train.py            # modèle 2 : DS-CNN -> results/dscnn.json
python scripts/train.py --model teacher               # professeur
python scripts/train.py --teacher teacher --name dscnn_kd  # DS-CNN distillé
python scripts/quantize.py --name dscnn_kd             # int8 -> models/dscnn_kd_int8.onnx
python scripts/train.py --model hybrid_temporal         # hybrides : hybrid_temporal, hybrid_channel, hybrid_pool
python scripts/quantize.py --name hybrid_temporal
```
