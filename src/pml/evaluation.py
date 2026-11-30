"""Métricas de pronóstico puntual, de intervalos y prueba de Diebold-Mariano."""
from __future__ import annotations

import numpy as np
from scipy import stats


# ----------------------------------------------------------------- pronóstico
def point_metrics(y, p, scale: float | None = None) -> dict:
    y, p = np.asarray(y, float), np.asarray(p, float)
    e = y - p
    d = {"MAE": np.mean(np.abs(e)), "RMSE": np.sqrt(np.mean(e ** 2)),
         # el sMAPE es inestable con precios cercanos a cero o negativos: solo como referencia
         "sMAPE_%": 100 * np.mean(2 * np.abs(e) / (np.abs(y) + np.abs(p) + 1e-9)),
         "Sesgo": np.mean(p - y), "MedAE": np.median(np.abs(e))}
    if scale:
        d["MASE"] = d["MAE"] / scale
    return d


def pinball(y, q, tau):
    y, q = np.asarray(y), np.asarray(q)
    return np.mean(np.maximum(tau * (y - q), (tau - 1) * (y - q)))


def diebold_mariano(e1, e2, h: int = 24, loss: str = "abs") -> tuple[float, float]:
    """Prueba de Diebold-Mariano con varianza HAC (h-1 rezagos) y corrección de Harvey-Leybourne-Newbold.
    H0: igual exactitud. Un estadístico negativo indica que el modelo 1 es más exacto."""
    e1, e2 = np.asarray(e1), np.asarray(e2)
    d = (np.abs(e1) - np.abs(e2)) if loss == "abs" else (e1 ** 2 - e2 ** 2)
    n = len(d)
    dc = d - d.mean()
    gamma = [np.dot(dc[k:], dc[:n - k]) / n for k in range(h)]
    var = gamma[0] + 2 * sum(gamma[1:])
    if var <= 0:
        return np.nan, np.nan
    dm = d.mean() / np.sqrt(var / n)
    hln = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    stat = dm * hln
    return float(stat), float(2 * stats.t.sf(abs(stat), df=n - 1))
