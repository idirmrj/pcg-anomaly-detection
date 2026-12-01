"""Métriques du challenge : sensibilité, spécificité, MAcc."""
import numpy as np


def se_sp_macc(y_true, y_pred) -> dict:
    """Se = anormaux bien détectés, Sp = normaux bien reconnus, MAcc = moyenne des deux."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    se = np.mean(y_pred[y_true == 1] == 1)
    sp = np.mean(y_pred[y_true == 0] == 0)
    return {"Se": round(float(se), 4), "Sp": round(float(sp), 4), "MAcc": round(float((se + sp) / 2), 4)}


def best_threshold(y_true, scores) -> float:
    """Seuil qui maximise la MAcc (à choisir sur la validation, jamais sur le test)."""
    candidates = np.unique(scores)
    maccs = [se_sp_macc(y_true, scores >= t)["MAcc"] for t in candidates]
    return float(candidates[int(np.argmax(maccs))])
