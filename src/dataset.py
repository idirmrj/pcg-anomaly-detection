"""Données pour le CNN : log-mel de chaque enregistrement, puis découpage en fenêtres.

Idée : on calcule UNE fois le log-mel de l'enregistrement entier (32 x n_trames),
puis une fenêtre de 3 s = une tranche de 151 colonnes. C'est aussi ce que fait la montre
en temps réel : elle calcule les trames au fil de l'eau et garde les 151 dernières.
"""
import numpy as np
import torch
from torch.utils.data import Dataset
from tqdm import tqdm

from src import config as C
from src.data import load_signal
from src.preprocessing import clean

CACHE = C.DATA_DIR / "logmel_cache.npz"
WIN_FRAMES = int(C.WIN_SEC * C.SR / C.HOP_LENGTH) + 1   # 151 colonnes = 3 s
HOP_FRAMES = int(C.HOP_SEC * C.SR / C.HOP_LENGTH)       # 25 colonnes = 0,5 s


def full_logmel(path: str) -> np.ndarray:
    """Log-mel de l'enregistrement entier : (N_MELS, n_trames)."""
    import librosa
    signal, sr = load_signal(path)
    x = clean(signal, sr)
    mel = librosa.feature.melspectrogram(y=x, sr=C.SR, n_fft=C.N_FFT, hop_length=C.HOP_LENGTH,
                                         n_mels=C.N_MELS, fmin=C.FMIN, fmax=C.FMAX)
    return np.log(mel + 1e-6).astype(np.float16)  # float16 : deux fois moins de mémoire


def load_logmels(df) -> dict:
    """{record: log-mel}. Calculé une fois puis relu depuis data/logmel_cache.npz."""
    if CACHE.exists():
        cache = np.load(CACHE)
        if set(df["record"]) <= set(cache.files):
            return {r: cache[r] for r in df["record"]}
    logmels = {r: full_logmel(p) for r, p in tqdm(zip(df["record"], df["path"]),
                                                   total=len(df), desc="log-mel")}
    np.savez(CACHE, **logmels)
    return logmels


def band_stats(logmels: dict, records) -> tuple[np.ndarray, np.ndarray]:
    """Moyenne et écart-type par bande mel, calculés sur le TRAIN uniquement."""
    allf = np.concatenate([logmels[r].astype(np.float32) for r in records], axis=1)
    return allf.mean(axis=1, keepdims=True), allf.std(axis=1, keepdims=True) + 1e-6


def all_windows(lm: np.ndarray) -> np.ndarray:
    """Toutes les fenêtres d'un enregistrement (pas de 0,5 s) : (n_fenetres, N_MELS, 151)."""
    starts = range(0, max(1, lm.shape[1] - WIN_FRAMES + 1), HOP_FRAMES)
    return np.stack([lm[:, s:s + WIN_FRAMES] for s in starts])


class RandomWindows(Dataset):
    """Entraînement : K fenêtres tirées au hasard par enregistrement, à chaque epoch.

    Chaque enregistrement compte autant, qu'il dure 5 s ou 120 s.
    """

    def __init__(self, logmels, records, labels, mean, std, k=4):
        self.logmels, self.mean, self.std, self.k = logmels, mean, std, k
        self.items = [(r, y) for r, y in zip(records, labels) for _ in range(k)]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        record, label = self.items[i]
        lm = self.logmels[record]
        start = np.random.randint(0, max(1, lm.shape[1] - WIN_FRAMES + 1))
        x = (lm[:, start:start + WIN_FRAMES].astype(np.float32) - self.mean) / self.std
        return torch.from_numpy(x).unsqueeze(0), torch.tensor(label, dtype=torch.float32)
