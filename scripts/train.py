"""Entraîne un modèle (DS-CNN ou professeur), avec ou sans distillation, et l'évalue par enregistrement.

Usage :
    python scripts/train.py                                   # DS-CNN seul        -> dscnn
    python scripts/train.py --model teacher --name teacher    # gros professeur    -> teacher
    python scripts/train.py --teacher teacher --name dscnn_kd # DS-CNN distillé    -> dscnn_kd

Étapes :
1. log-mel de chaque enregistrement (cache data/logmel_cache.npz)
2. entraînement : K fenêtres de 3 s tirées au hasard par enregistrement à chaque epoch
3. à chaque epoch : MAcc PAR ENREGISTREMENT sur la validation
4. meilleur modèle (val) -> seuil réglé sur la val -> score sur le test
Sorties : models/<name>.pt et results/<name>.json

Distillation : le petit modèle apprend à la fois les vrais labels ET les probas "adoucies"
du professeur. Le professeur dit par exemple "70 % anormal" au lieu de juste "anormal" :
c'est plus riche qu'un label 0/1, et ça aide un petit modèle à mieux généraliser.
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
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.append(str(Path(__file__).resolve().parents[1]))
from src import config as C  # noqa: E402
from src.dataset import RandomWindows, all_windows, band_stats, load_logmels  # noqa: E402
from src.metrics import best_threshold, se_sp_macc  # noqa: E402
from src.model import MODELS, count_macs, count_params  # noqa: E402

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


def load_teacher(name, device):
    """Recharge un professeur déjà entraîné (models/<name>.pt)."""
    ckpt = torch.load(MODELS_DIR / f"{name}.pt", weights_only=False)
    teacher = MODELS[ckpt["model"]]().to(device)
    teacher.load_state_dict(ckpt["state_dict"])
    return teacher.eval()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="dscnn", choices=list(MODELS))
    p.add_argument("--name", default=None, help="nom des fichiers de sortie (défaut : le modèle)")
    p.add_argument("--teacher", default=None, help="nom du professeur pour distiller (ex : teacher)")
    p.add_argument("--T", type=float, default=2.0, help="température de distillation")
    p.add_argument("--alpha", type=float, default=0.5, help="poids des vrais labels (1 = pas de distillation)")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--k", type=int, default=4, help="fenêtres tirées par enregistrement et par epoch")
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--patience", type=int, default=10, help="arrêt si la val ne progresse plus")
    p.add_argument("--seed", type=int, default=C.SEED)
    args = p.parse_args()
    args.name = args.name or args.model

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # --- Données
    splits = pd.read_csv(C.ROOT / "splits" / "splits.csv")
    df = splits.merge(pd.read_csv(C.LABELS_CSV)[["record", "path"]], on="record")
    logmels = load_logmels(df)
    tr, va, te = (df[df.split == s] for s in ("train", "val", "test"))
    mean, std = band_stats(logmels, tr["record"])
    loader = DataLoader(RandomWindows(logmels, tr["record"], tr["label"], mean, std, k=args.k),
                        batch_size=args.batch, shuffle=True)

    # --- Modèle, loss pondérée (les anormaux sont ~4 fois moins nombreux)
    model = MODELS[args.model]().to(device)
    pos_weight = torch.tensor((tr.label == 0).sum() / (tr.label == 1).sum(), device=device)
    hard_loss = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    teacher = load_teacher(args.teacher, device) if args.teacher else None
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    print(f"{args.name} : {count_params(model)} paramètres, {count_macs(model) / 1e6:.2f} M MACs par fenêtre, "
          f"device={device}" + (f", distillation depuis '{args.teacher}' (T={args.T}, alpha={args.alpha})"
                                if teacher else "") + "\n")

    # --- Entraînement
    MODELS_DIR.mkdir(exist_ok=True)
    ckpt = MODELS_DIR / f"{args.name}.pt"
    best, wait, history = -1.0, 0, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, total, n = time.time(), 0.0, 0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = hard_loss(logits, y)
            if teacher is not None:
                with torch.no_grad():
                    soft = torch.sigmoid(teacher(x) / args.T)   # probas adoucies du professeur
                kd = F.binary_cross_entropy_with_logits(logits / args.T, soft) * args.T ** 2
                loss = args.alpha * loss + (1 - args.alpha) * kd
            opt.zero_grad()
            loss.backward()
            opt.step()
            total, n = total + loss.item() * len(y), n + len(y)

        val_scores = recording_scores(model, logmels, va["record"], mean, std, device)
        val_macc = se_sp_macc(va["label"], val_scores >= best_threshold(va["label"], val_scores))["MAcc"]
        history.append({"epoch": epoch, "train_loss": round(total / n, 4), "val_macc": val_macc})
        print(f"epoch {epoch:3d}  loss {total / n:.4f}  val MAcc {val_macc:.4f}  ({time.time() - t0:.0f} s)")

        if val_macc > best:
            best, wait = val_macc, 0
            torch.save({"model": args.model, "state_dict": model.state_dict(), "mean": mean, "std": std}, ckpt)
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
        "modele": args.model,
        "distillation": {"professeur": args.teacher, "T": args.T, "alpha": args.alpha} if teacher else None,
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
