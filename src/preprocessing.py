"""Prétraitement : filtrage, rééchantillonnage, fenêtrage, log-mel.

Tout ce qui est ici devra aussi tourner sur la cible embarquée,
donc on reste sur des opérations simples (filtre IIR, FFT).
"""
import librosa
import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt

from src import config as C


def bandpass(signal: np.ndarray, sr: int, low: float = C.BAND[0], high: float = C.BAND[1],
             order: int = C.FILTER_ORDER) -> np.ndarray:
    """Passe-bande Butterworth : garde les fréquences utiles du coeur (25-400 Hz)."""
    sos = butter(order, [low, high], btype="bandpass", fs=sr, output="sos")
    return sosfiltfilt(sos, signal)


def resample(signal: np.ndarray, sr_in: int, sr_out: int = C.SR) -> np.ndarray:
    """Rééchantillonnage (ex : 2000 Hz -> 1000 Hz)."""
    if sr_in == sr_out:
        return signal
    g = np.gcd(sr_in, sr_out)
    return resample_poly(signal, sr_out // g, sr_in // g)


def normalize(signal: np.ndarray) -> np.ndarray:
    """Met le signal à la même échelle quel que soit le stéthoscope (max absolu = 1)."""
    return signal / (np.max(np.abs(signal)) + 1e-8)


def clean(signal: np.ndarray, sr: int) -> np.ndarray:
    """Filtrage + rééchantillonnage + normalisation."""
    signal = bandpass(signal, sr)
    signal = resample(signal, sr)
    return normalize(signal).astype(np.float32)


def make_windows(signal: np.ndarray, sr: int = C.SR, win_sec: float = C.WIN_SEC,
                 hop_sec: float = C.HOP_SEC) -> np.ndarray:
    """Découpe en fenêtres qui se chevauchent. Renvoie un tableau (n_fenetres, win)."""
    win, hop = int(win_sec * sr), int(hop_sec * sr)
    if len(signal) < win:  # enregistrement trop court : on complète avec des zéros
        signal = np.pad(signal, (0, win - len(signal)))
    starts = range(0, len(signal) - win + 1, hop)
    return np.stack([signal[s:s + win] for s in starts])


def logmel(window: np.ndarray, sr: int = C.SR) -> np.ndarray:
    """Une fenêtre de 3 s -> image log-mel (N_MELS, ~150)."""
    mel = librosa.feature.melspectrogram(
        y=window, sr=sr, n_fft=C.N_FFT, hop_length=C.HOP_LENGTH,
        n_mels=C.N_MELS, fmin=C.FMIN, fmax=C.FMAX, power=2.0,
    )
    return np.log(mel + 1e-6).astype(np.float32)


def recording_to_features(signal: np.ndarray, sr: int) -> np.ndarray:
    """Pipeline complet pour un enregistrement : (n_fenetres, N_MELS, n_trames)."""
    windows = make_windows(clean(signal, sr))
    return np.stack([logmel(w) for w in windows])
