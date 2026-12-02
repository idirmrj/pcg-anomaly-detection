"""Entraîne le DS-CNN et l'évalue par enregistrement.

Usage :
    python scripts/train_dscnn.py                 # réglages par défaut
    python scripts/train_dscnn.py --epochs 60     # plus long

Étapes :
1. log-mel de chaque enregistrement (mis en cache dans data/logmel_cache.npz)
2. entraînement : K fenêtres de 3 s tirées au hasard par enregistrement à chaque epoch
3. à chaque epoch : MAcc PAR ENREGISTREMENT sur la validation
   (proba de chaque fenêtre, moyenne sur l'enregistrement, meilleur seuil)
4. on garde le meilleur modèle (val), on règle le seuil sur la val, on évalue sur le test
Sorties : models/dscnn.pt et results/dscnn.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.append(str(Path(__file__).resolve().parents[1]))
from src import config as C  # noqa: E402
from src.dataset import RandomWindows, all_windows, band_stats, load_logmels  # noqa: E402
from src.metrics import best_threshold, se_sp_macc  # noqa: E402
from src.model import DSCNN, count_macs, count_params  # noqa: E402

MODELS_DIR = C.ROOT / "models"


@torch.no_grad()
def recording_scores(model, logmels, records, mean, std, device) -> np.ndarray:
    """Une proba par enregistrement = moyenne des probas de toutes ses fenêtres."""
    model.eval()
    scores = []
    for r in records:
        x = (all_windows(logmels[r]).astype(np.float32) - mean) / std
        x = torch.from_numpy(x).unsqueeze(1).to(device)          # (n_fenetres, 1, 32, 151)
        scores.append(torch.sigmoid(model(x)).mean().item())
    return np.array(scores)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--k", type=int, default=4, help="fenêtres tirées par enregistrement et par epoch")
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--patience", type=int, default=10, help="arrêt si la val ne progresse plus")
    p.add_argument("--name", default="dscnn")
    args = p.parse_args()

    torch.manual_seed(C.SEED)
    np.random.seed(C.SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # --- Données
    splits = pd.read_csv(C.ROOT / "splits" / "splits.csv")
    df = splits.merge(pd.read_csv(C.LABELS_CSV)[["record", "path"]], on="record")
    logmels = load_logmels(df)
    tr, va, te = (df[df.split == s] for s in ("train", "val", "test"))
    mean, std = band_stats(logmels, tr["record"])

    train_ds = RandomWindows(logmels, tr["record"], tr["label"], mean, std, k=args.k)
    loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True)

    # --- Modèle, loss pondérée (les anormaux sont ~4 fois moins nombreux)
    model = DSCNN().to(device)
    pos_weight = torch.tensor((tr.label == 0).sum() / (tr.label == 1).sum(), device=device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    print(f"{count_params(model)} paramètres, {count_macs(model) / 1e6:.2f} M MACs par fenêtre, "
          f"device={device}, pos_weight={pos_weight.item():.2f}\n")

    # --- Entraînement
    MODELS_DIR.mkdir(exist_ok=True)
    ckpt = MODELS_DIR / f"{args.name}.pt"
    best, wait, history = -1.0, 0, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, total = time.time(), 0.0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            total += loss.item() * len(y)

        val_scores = recording_scores(model, logmels, va["record"], mean, std, device)
        val_macc = se_sp_macc(va["label"], val_scores >= best_threshold(va["label"], val_scores))["MAcc"]
        train_loss = total / len(train_ds)
        history.append({"epoch": epoch, "train_loss": round(train_loss, 4), "val_macc": val_macc})
        print(f"epoch {epoch:3d}  loss {train_loss:.4f}  val MAcc {val_macc:.4f}  ({time.time() - t0:.0f} s)")

        if val_macc > best:
            best, wait = val_macc, 0
            torch.save({"state_dict": model.state_dict(), "mean": mean, "std": std}, ckpt)
        else:
            wait += 1
            if wait >= args.patience:
                print(f"Arrêt : pas de progrès depuis {args.patience} epochs")
                break

    # --- Évaluation finale avec le meilleur modèle
    model.load_state_dict(torch.load(ckpt, weights_only=False)["state_dict"])
    val_scores = recording_scores(model, logmels, va["record"], mean, std, device)
    test_scores = recording_scores(model, logmels, te["record"], mean, std, device)
    seuil = best_threshold(va["label"], val_scores)

    n_params = count_params(model)
    results = {
        "modele": "DS-CNN (log-mel 32x151, 4 blocs depthwise separable)",
        "parametres": n_params,
        "taille_float32_ko": round(n_params * 4 / 1024, 1),
        "taille_int8_ko_estimee": round(n_params / 1024, 1),
        "macs_par_fenetre": count_macs(model),
        "seuil": round(seuil, 4),
        "val": se_sp_macc(va["label"], val_scores >= seuil),
        "test": se_sp_macc(te["label"], test_scores >= seuil),
        "meilleure_epoch": max(history, key=lambda h: h["val_macc"])["epoch"],
        "reglages": vars(args),
        "historique": history,
    }
    out = C.RESULTS_DIR / f"{args.name}.json"
    out.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    summary = {k: v for k, v in results.items() if k not in ("historique", "reglages")}
    print("\n" + json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\n-> {out}\n-> {ckpt}")


if __name__ == "__main__":
    main()
