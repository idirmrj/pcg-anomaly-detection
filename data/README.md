# Données

Ce dossier n'est pas versionné (sauf ce README). Pour le remplir :

```bash
python scripts/download_data.py
```

Contenu attendu après téléchargement :

```
data/
├── raw/
│   ├── training-a/   a0001.wav, a0001.hea, ..., REFERENCE.csv
│   ├── ...
│   └── training-f/
├── annotations/
│   └── training-a/REFERENCE_withSQI.csv  (record, label, qualité)
└── labels.csv        # table unique créée par le script
```

Source : Liu et al., "An open access database for the evaluation of heart sound algorithms",
Physiol. Meas. 37(12), 2016. https://physionet.org/content/challenge-2016/1.0.0/
