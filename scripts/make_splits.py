"""Découpe les enregistrements en train / val / test, une fois pour toutes.

Usage :
    python scripts/make_splits.py

- Découpage PAR ENREGISTREMENT : toutes les fenêtres d'un enregistrement restent dans le même split.
- Stratifié par (sous-base, label) : chaque split a les mêmes proportions de bases et de classes.
- Le résultat (splits/splits.csv) est versionné dans git : tout le monde utilise les mêmes splits.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))
from src.config import ROOT, SEED  # noqa: E402
from src.data import load_labels  # noqa: E402

SPLITS_CSV = ROOT / "splits" / "splits.csv"
TRAIN, VAL = 0.70, 0.15  # le reste (0.15) va au test


def main() -> None:
    df = load_labels()  # qualité exploitable seulement
    rng = np.random.default_rng(SEED)
    df["split"] = ""

    # Dans chaque groupe (sous-base, label), on mélange puis on coupe 70 / 15 / 15
    for _, idx in df.groupby(["subset", "label"]).groups.items():
        idx = rng.permutation(np.array(idx))
        n_train = round(TRAIN * len(idx))
        n_val = round(VAL * len(idx))
        df.loc[idx[:n_train], "split"] = "train"
        df.loc[idx[n_train:n_train + n_val], "split"] = "val"
        df.loc[idx[n_train + n_val:], "split"] = "test"

    SPLITS_CSV.parent.mkdir(exist_ok=True)
    df[["record", "subset", "label", "split"]].to_csv(SPLITS_CSV, index=False)

    print(f"Splits écrits dans {SPLITS_CSV}\n")
    print(df.groupby("split").agg(n=("record", "size"), anormaux=("label", "mean")).round(3))
    print()
    print(pd.crosstab(df["subset"], df["split"]))


if __name__ == "__main__":
    main()
