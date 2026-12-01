"""Chargement des labels et des signaux."""
import numpy as np
import pandas as pd
import soundfile as sf

from src.config import DATA_DIR, LABELS_CSV


def load_labels(keep_unsure: bool = False) -> pd.DataFrame:
    """Table des enregistrements. Par défaut, on écarte ceux de qualité incertaine."""
    df = pd.read_csv(LABELS_CSV)
    if not keep_unsure:
        df = df[df["quality"] == 1].reset_index(drop=True)
    return df


def load_signal(path: str) -> tuple[np.ndarray, int]:
    """Charge un .wav (chemin relatif à data/) et renvoie (signal float32, fréquence)."""
    signal, sr = sf.read(DATA_DIR / path, dtype="float32")
    return signal, sr
