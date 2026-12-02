"""Baseline classique : MFCC + SVM, une décision par enregistrement.

Usage :
    python scripts/baseline_svm.py

Étapes :
1. pour chaque enregistrement : filtrage -> MFCC (13 coefficients + leurs dérivées)
   -> moyenne et écart-type dans le temps = 52 features
2. SVM (noyau RBF, classes pondérées pour le déséquilibre) entraîné sur le train
3. seuil de décision choisi sur la validation pour maximiser la MAcc
4. score final sur le test -> results/baseline_svm.json
"""
import json
import sys
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from tqdm import tqdm

sys.path.append(str(Path(__file__).resolve().parents[1]))
from src import config as C  # noqa: E402
from src.data import load_signal  # noqa: E402
from src.metrics import best_threshold, se_sp_macc  # noqa: E402
from src.preprocessing import clean  # noqa: E402

SPLITS_CSV = C.ROOT / "splits" / "splits.csv"
FEATURES_CACHE = C.DATA_DIR / "features_mfcc.npz"
N_MFCC = 13


def mfcc_features(path: str) -> np.ndarray:
    """Un enregistrement -> vecteur de 52 features (moyenne et écart-type des MFCC et deltas)."""
    signal, sr = load_signal(path)
    x = clean(signal, sr)
    mfcc = librosa.feature.mfcc(y=x, sr=C.SR, n_mfcc=N_MFCC, n_fft=C.N_FFT,
                                hop_length=C.HOP_LENGTH, n_mels=C.N_MELS, fmin=C.FMIN, fmax=C.FMAX)
    delta = librosa.feature.delta(mfcc)
    feats = np.vstack([mfcc, delta])                       # (26, n_trames)
    return np.concatenate([feats.mean(axis=1), feats.std(axis=1)])  # (52,)


def load_features(df: pd.DataFrame) -> np.ndarray:
    """Calcule les features une fois, puis les relit depuis le cache."""
    if FEATURES_CACHE.exists():
        cache = np.load(FEATURES_CACHE, allow_pickle=True)
        if list(cache["records"]) == list(df["record"]):
            return cache["X"]
    X = np.stack([mfcc_features(p) for p in tqdm(df["path"], desc="MFCC")])
    np.savez(FEATURES_CACHE, X=X, records=df["record"].to_numpy())
    return X


def main() -> None:
    splits = pd.read_csv(SPLITS_CSV)
    labels = pd.read_csv(C.LABELS_CSV)[["record", "path"]]
    df = splits.merge(labels, on="record")
    X = load_features(df)
    y = df["label"].to_numpy()
    tr, va, te = (df["split"] == s for s in ("train", "val", "test"))

    model = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1.0, class_weight="balanced"))
    model.fit(X[tr], y[tr])

    # Score continu (distance à la frontière), puis seuil réglé sur la validation
    seuil = best_threshold(y[va], model.decision_function(X[va]))
    results = {
        "modele": "MFCC (13 + deltas, moyenne/écart-type) + SVM RBF",
        "n_features": int(X.shape[1]),
        "seuil": round(seuil, 4),
        "val": se_sp_macc(y[va], model.decision_function(X[va]) >= seuil),
        "test": se_sp_macc(y[te], model.decision_function(X[te]) >= seuil),
        "n_support_vectors": int(model[-1].n_support_.sum()),
    }

    out = C.RESULTS_DIR / "baseline_svm.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
