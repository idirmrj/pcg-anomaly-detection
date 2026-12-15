"""Exporte un modèle entraîné en ONNX, le quantifie en int8 et compare float32 vs int8.

Usage :
    python scripts/quantize.py                  # quantifie models/dscnn.pt
    python scripts/quantize.py --name dscnn_kd  # quantifie le modèle distillé

Étapes :
1. export ONNX float32 (entrée : une fenêtre log-mel 1x1x32x151, comme sur la montre)
2. quantification int8 "post-entraînement" : pas de réentraînement, on fait passer
   quelques centaines de fenêtres du train pour mesurer les plages de valeurs (calibration)
3. évaluation par enregistrement des deux versions (seuil réglé sur la val, score sur le test)
Sorties : models/<name>.onnx, models/<name>_int8.onnx (à envoyer sur ST Edge AI Developer Cloud)
          results/<name>_int8.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import numpy_helper
import pandas as pd
import torch
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process

sys.path.append(str(Path(__file__).resolve().parents[1]))
from src import config as C  # noqa: E402
from src.dataset import WIN_FRAMES, all_windows, load_logmels  # noqa: E402
from src.metrics import best_threshold, se_sp_macc  # noqa: E402
from src.model import MODELS  # noqa: E402

MODELS_DIR = C.ROOT / "models"


class Calibration(CalibrationDataReader):
    """Fournit des fenêtres du TRAIN pour mesurer les plages de valeurs de chaque couche."""

    def __init__(self, logmels, records, mean, std, n=300):
        rng = np.random.default_rng(C.SEED)
        self.windows = []
        for r in rng.choice(list(records), size=n):
            lm = logmels[r]
            s = rng.integers(0, max(1, lm.shape[1] - WIN_FRAMES + 1))
            x = (lm[:, s:s + WIN_FRAMES].astype(np.float32) - mean) / std
            self.windows.append({"logmel": x[None, None]})
        self.it = iter(self.windows)

    def get_next(self):
        return next(self.it, None)


def recording_scores(session, logmels, records, mean, std) -> np.ndarray:
    """Une proba par enregistrement : on passe les fenêtres une par une, comme sur la montre."""
    scores = []
    for r in records:
        windows = (all_windows(logmels[r]).astype(np.float32) - mean) / std
        logits = [session.run(None, {"logmel": w[None, None]})[0].item() for w in windows]
        scores.append(np.mean(1 / (1 + np.exp(-np.array(logits)))))
    return np.array(scores)


def weights_ko(path) -> float:
    """Place réelle des poids (ce qui ira en Flash), sans l'enrobage du fichier ONNX."""
    model = onnx.load(str(path))
    return round(sum(numpy_helper.to_array(t).nbytes for t in model.graph.initializer) / 1024, 1)


def evaluate(path, logmels, va, te, mean, std) -> dict:
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    val = recording_scores(session, logmels, va["record"], mean, std)
    test = recording_scores(session, logmels, te["record"], mean, std)
    seuil = best_threshold(va["label"], val)
    return {"poids_ko": weights_ko(path), "taille_fichier_ko": round(path.stat().st_size / 1024, 1),
            "seuil": round(seuil, 4),
            "val": se_sp_macc(va["label"], val >= seuil), "test": se_sp_macc(te["label"], test >= seuil)}, test


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="dscnn", help="modèle entraîné à quantifier (models/<name>.pt)")
    args = p.parse_args()

    ckpt = torch.load(MODELS_DIR / f"{args.name}.pt", weights_only=False)
    model = MODELS[ckpt.get("model", "dscnn")]()
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    mean, std = ckpt["mean"], ckpt["std"]

    # 1. Export ONNX float32, une fenêtre à la fois (batch = 1, comme sur la montre)
    f32 = MODELS_DIR / f"{args.name}.onnx"
    torch.onnx.export(model, torch.zeros(1, 1, C.N_MELS, WIN_FRAMES), f32,
                      input_names=["logmel"], output_names=["logit"], opset_version=17, dynamo=False)

    # 2. Quantification int8 (poids par canal, activations calibrées sur le train)
    splits = pd.read_csv(C.ROOT / "splits" / "splits.csv")
    df = splits.merge(pd.read_csv(C.LABELS_CSV)[["record", "path"]], on="record")
    logmels = load_logmels(df)
    tr, va, te = (df[df.split == s] for s in ("train", "val", "test"))

    prep = MODELS_DIR / f"{args.name}_prep.onnx"
    quant_pre_process(str(f32), str(prep))               # fusionne BatchNorm dans les convs, etc.
    int8 = MODELS_DIR / f"{args.name}_int8.onnx"
    quantize_static(str(prep), str(int8), Calibration(logmels, tr["record"], mean, std),
                    quant_format=QuantFormat.QDQ, per_channel=True,
                    activation_type=QuantType.QInt8, weight_type=QuantType.QInt8)
    prep.unlink()

    # 3. Évaluation des deux versions
    print("Évaluation float32 puis int8 (fenêtre par fenêtre, quelques minutes)...")
    res_f32, scores_f32 = evaluate(f32, logmels, va, te, mean, std)
    res_int8, scores_int8 = evaluate(int8, logmels, va, te, mean, std)
    results = {"modele": args.name, "float32": res_f32, "int8": res_int8,
               "perte_macc_test": round(res_f32["test"]["MAcc"] - res_int8["test"]["MAcc"], 4),
               # écart moyen des probas float32 / int8 sur le test : mesure directe de la dégradation
               "ecart_proba_moyen": round(float(np.abs(scores_f32 - scores_int8).mean()), 4)}

    out = C.RESULTS_DIR / f"{args.name}_int8.json"
    out.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"\n-> {out}\n-> {f32}\n-> {int8}  (fichier pour ST Edge AI Developer Cloud)")


if __name__ == "__main__":
    main()
