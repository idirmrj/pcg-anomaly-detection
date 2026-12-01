"""Tous les réglages du pipeline au même endroit."""
from pathlib import Path

# Chemins
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
LABELS_CSV = DATA_DIR / "labels.csv"
RESULTS_DIR = ROOT / "results"

SUBSETS = ["training-a", "training-b", "training-c", "training-d", "training-e", "training-f"]

# Signal
ORIG_SR = 2000          # fréquence d'origine des .wav
SR = 1000               # on rééchantillonne à 1 kHz (rien d'utile au-dessus de 500 Hz)
BAND = (25, 400)        # passe-bande en Hz
FILTER_ORDER = 4

# Fenêtrage
WIN_SEC = 3.0           # durée d'une fenêtre (3-4 battements)
HOP_SEC = 0.5           # une nouvelle fenêtre toutes les 0,5 s

# Log-mel
# N_FFT = 128 : trame de 128 ms, résolution ~7,8 Hz => ~48 cases de fréquence dans 25-400 Hz,
# assez pour remplir 32 bandes mel (avec N_FFT = 64, il n'y a que ~24 cases pour 32 bandes :
# chaque bande ne contient que 1 ou 2 cases, donc des bandes redondantes).
# A comparer en exploration : N_FFT = 64 avec N_MELS = 16.
N_FFT = 128
HOP_LENGTH = 20         # pas entre trames : 20 ms => ~150 trames par fenêtre de 3 s
N_MELS = 32
FMIN, FMAX = 25, 400

SEED = 42
