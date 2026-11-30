"""Figuras del reporte."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "font.size": 9, "axes.titlesize": 10,
                     "legend.frameon": False})
ACTUAL = "#222222"
MODEL_COLORS = {"lightgbm": "#1f6feb", "ensamble": "#7b5ea7", "ridge": "#2a9d8f", "mstl": "#e9a03b",
                "naive_d1": "#9aa5b1", "naive_d7": "#c9ced6"}


def _save(fig, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------- EDA
def eda_overview(W: pd.DataFrame, path, title):
    fig, ax = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    W.resample("D").mean().plot(ax=ax[0], lw=0.8, legend=False)
    ax[0].set_title(f"{title}: promedio diario por nodo ($/MWh)")
    W.sub(W.median(axis=1), axis=0).resample("D").mean().plot(ax=ax[1], lw=0.8)
    ax[1].set_title("Desviación respecto a la mediana de la zona (pérdidas + congestión locales)")
    ax[1].legend(ncol=5, fontsize=7, loc="upper left")
    _save(fig, path)


def eda_heatmap(W: pd.DataFrame, path, title):
    z = W.mean(axis=1)
    H = z.groupby([z.index.dayofweek, z.index.hour]).median().unstack()
    fig, ax = plt.subplots(figsize=(10, 3))
    im = ax.imshow(H.values, aspect="auto", cmap="viridis")
    ax.set_yticks(range(7), ["Lun", "Mar", "Mié", "Jue", "Vie", "Sáb", "Dom"])
    ax.set_xticks(range(0, 24, 2), range(1, 25, 2))
    ax.set_xlabel("Hora (hora-ending)"); ax.set_title(title)
    fig.colorbar(im, ax=ax, label="$/MWh")
    _save(fig, path)


# ----------------------------------------------------------------- pronóstico
def metric_bars(val: pd.DataFrame, hold: pd.DataFrame, path, metric="MAE"):
    order = val.sort_values(metric).index
    x = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.bar(x - 0.2, val.loc[order, metric], 0.4, label="Validación (ene-mar 2025)", color="#1f6feb")
    ax.bar(x + 0.2, hold.reindex(order)[metric], 0.4, label="Holdout (abr-jun 2025)", color="#d1495b")
    ax.set_xticks(x, order); ax.set_ylabel(f"{metric} ($/MWh)"); ax.set_title(f"{metric} por modelo, todos los nodos")
    ax.legend()
    _save(fig, path)


def forecast_vs_actual(point: pd.DataFrame, quantiles: pd.DataFrame, node: str, models: list[str], path, days=10):
    g = point[point.node == node]
    start = g.ts.max() - pd.Timedelta(days=days)
    g = g[g.ts > start]
    fig, ax = plt.subplots(figsize=(12, 3.6))
    q = quantiles[(quantiles.node == node) & (quantiles.ts > start)].sort_values("ts")
    if len(q):
        ax.fill_between(q.ts, q.lgbm_q10, q.lgbm_q90, color="#1f6feb", alpha=0.12, label="LightGBM P10-P90")
    a = g.drop_duplicates("ts").sort_values("ts")
    ax.plot(a.ts, a.y_true, color=ACTUAL, lw=1.6, label="Real")
    for m in models:
        s = g[g.model == m].sort_values("ts")
        ax.plot(s.ts, s.y_pred, lw=1, color=MODEL_COLORS.get(m), label=m)
    ax.set_title(f"{node}: pronóstico día en adelanto vs real (últimos {days} días del holdout)")
    ax.set_ylabel("$/MWh"); ax.legend(ncol=7, fontsize=7, loc="upper left")
    _save(fig, path)


def heat_table(T: pd.DataFrame, path, title, fmt="{:.0f}", cmap="RdYlGn_r"):
    fig, ax = plt.subplots(figsize=(max(5, 0.8 * T.shape[1] + 2), max(2.5, 0.35 * T.shape[0] + 1.2)))
    im = ax.imshow(T.values.astype(float), aspect="auto", cmap=cmap)
    ax.set_xticks(range(T.shape[1]), T.columns, rotation=30, ha="right")
    ax.set_yticks(range(T.shape[0]), T.index)
    for i in range(T.shape[0]):
        for j in range(T.shape[1]):
            if pd.notna(T.values[i, j]):
                ax.text(j, i, fmt.format(T.values[i, j]), ha="center", va="center", fontsize=7)
    ax.set_title(title); fig.colorbar(im, ax=ax)
    _save(fig, path)


def monthly_mae(by_month: pd.DataFrame, models: list[str], path, title):
    fig, ax = plt.subplots(figsize=(10, 3.4))
    for m in [m for m in models if m in by_month]:
        ax.plot(by_month.index, by_month[m], marker="o", ms=3, lw=1.4 if m == models[0] else 1,
                color=MODEL_COLORS.get(m), label=m)
    ax.set_ylabel("MAE ($/MWh)"); ax.set_title(title); ax.legend(ncol=4)
    ax.tick_params(axis="x", rotation=30)
    _save(fig, path)
