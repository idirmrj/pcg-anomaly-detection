"""Télécharge le jeu PhysioNet/CinC Challenge 2016 et crée data/labels.csv.

Usage :
    python scripts/download_data.py

Ce que fait le script :
1. télécharge training.zip (les 6 sous-bases training-a ... training-f) et le dézippe dans data/raw/
2. télécharge les annotations "updated" (label + qualité du signal) pour chaque sous-base
3. fusionne tout dans data/labels.csv : record, subset, label, quality, path
"""
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd
from tqdm import tqdm

sys.path.append(str(Path(__file__).resolve().parents[1]))
from src.config import DATA_DIR, RAW_DIR, LABELS_CSV, SUBSETS  # noqa: E402

BASE_URL = "https://physionet.org/files/challenge-2016/1.0.0"
TRAINING_ZIP_URL = f"{BASE_URL}/training.zip"
SQI_URL = BASE_URL + "/annotations/updated/{subset}/REFERENCE_withSQI.csv"


def download(url: str, dest: Path) -> None:
    """Télécharge un fichier avec une barre de progression."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url) as resp, open(dest, "wb") as f:
        total = int(resp.headers.get("Content-Length", 0)) or None
        with tqdm(total=total, unit="B", unit_scale=True, desc=dest.name) as bar:
            while chunk := resp.read(1 << 20):
                f.write(chunk)
                bar.update(len(chunk))


def get_training_data() -> None:
    """Récupère et dézippe training-a ... training-f dans data/raw/."""
    if all((RAW_DIR / s / "REFERENCE.csv").exists() for s in SUBSETS):
        print("Données déjà présentes dans data/raw/, on saute le téléchargement.")
        return

    zip_path = DATA_DIR / "training.zip"
    if not zip_path.exists():
        print(f"Téléchargement de {TRAINING_ZIP_URL}")
        download(TRAINING_ZIP_URL, zip_path)

    print("Extraction...")
    tmp = DATA_DIR / "_tmp"
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(tmp)

    # Le zip peut contenir un dossier parent : on cherche chaque training-x où qu'il soit
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for subset in SUBSETS:
        found = [p for p in tmp.rglob(subset) if (p / "REFERENCE.csv").exists()]
        if not found:
            raise FileNotFoundError(f"{subset} introuvable dans le zip")
        shutil.move(str(found[0]), RAW_DIR / subset)
    shutil.rmtree(tmp)
    print(f"Données extraites dans {RAW_DIR}")


def get_quality_annotations() -> None:
    """Télécharge REFERENCE_withSQI.csv (label + qualité) pour chaque sous-base."""
    for subset in SUBSETS:
        dest = DATA_DIR / "annotations" / subset / "REFERENCE_withSQI.csv"
        if not dest.exists():
            download(SQI_URL.format(subset=subset), dest)


def build_labels() -> pd.DataFrame:
    """Crée une table unique : une ligne par enregistrement."""
    rows = []
    for subset in SUBSETS:
        sqi = pd.read_csv(DATA_DIR / "annotations" / subset / "REFERENCE_withSQI.csv",
                          header=None, names=["record", "label", "quality"])
        sqi["subset"] = subset
        rows.append(sqi)
    df = pd.concat(rows, ignore_index=True)

    # Dans les fichiers PhysioNet : 1 = anormal, -1 = normal. On passe en 1 / 0.
    df["label"] = (df["label"] == 1).astype(int)
    df["path"] = df.apply(lambda r: f"raw/{r.subset}/{r.record}.wav", axis=1)

    missing = [p for p in df["path"] if not (DATA_DIR / p).exists()]
    if missing:
        print(f"Attention : {len(missing)} fichiers .wav manquants (ex : {missing[:3]})")

    df = df[["record", "subset", "label", "quality", "path"]]
    df.to_csv(LABELS_CSV, index=False)
    return df


def main() -> None:
    get_training_data()
    get_quality_annotations()
    df = build_labels()

    print(f"\n{len(df)} enregistrements -> {LABELS_CSV}")
    print(df.groupby("subset").agg(n=("record", "size"),
                                   anormaux=("label", "sum"),
                                   qualite_incertaine=("quality", lambda q: (q == 0).sum())))
    print(f"\nTotal anormaux : {df.label.sum()} ({df.label.mean():.1%})")
    print(f"Total qualité incertaine : {(df.quality == 0).sum()}")


if __name__ == "__main__":
    main()
