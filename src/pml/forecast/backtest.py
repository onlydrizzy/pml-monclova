"""Backtest rolling-origin (ventana expansiva, reentrenamiento mensual) y comparación de modelos."""
from __future__ import annotations

import logging
import time

import numpy as np
import pandas as pd

from pml.data import wide
from pml.evaluation import diebold_mariano, pinball, point_metrics
from pml.features import NodeScaler, build_features, feature_columns
from pml.forecast.ml import TABULAR, make_model
from pml.forecast.stats import mstl_backtest

log = logging.getLogger("pml.forecast")
BASELINES = {"naive_d1", "naive_d7"}


def _by_node(values, nodes, fn):
    out = np.empty(len(values), dtype=float)
    for n in np.unique(nodes):
        m = nodes == n
        out[m] = fn(np.asarray(values)[m], n)
    return out


def conformal_quantiles(F, tr, te, cols, quantiles, seed, calib_days=28):
    """Regresión cuantílica conformalizada (Romano et al., 2019). Los modelos cuantílicos se ajustan con la
    ventana de entrenamiento sin sus últimos ``calib_days``; esos días de calibración dan la corrección
    aditiva que restablece la cobertura nominal del intervalo [q_lo, q_hi]."""
    q_lo, q_hi = quantiles
    cut = F.loc[tr, "ts"].max() - pd.Timedelta(days=calib_days)
    fit, cal = tr & (F.ts <= cut), tr & (F.ts > cut)
    m_lo = make_model("lightgbm", cols, seed, quantile=q_lo).fit(F.loc[fit, cols], F.loc[fit, "y"])
    m_hi = make_model("lightgbm", cols, seed, quantile=q_hi).fit(F.loc[fit, cols], F.loc[fit, "y"])
    y = F.loc[cal, "y"].values
    score = np.maximum(m_lo.predict(F.loc[cal, cols]) - y, y - m_hi.predict(F.loc[cal, cols]))
    n, alpha = len(score), 1 - (q_hi - q_lo)
    corr = np.quantile(score, min(1.0, np.ceil((n + 1) * (1 - alpha)) / n))
    X = F.loc[te, cols]
    return m_lo.predict(X) - corr, m_hi.predict(X) + corr


def fold_starts(cfg: dict, W: pd.DataFrame) -> list[pd.Timestamp]:
    b = cfg["forecast"]["backtest"]
    return list(pd.date_range(b["test_start"], W.index.max(), freq=b["fold_freq"]))


def run(tidy: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Devuelve (predicciones, tiempos). Predicciones: ts, node, model, fold, y_true, y_pred."""
    fc = cfg["forecast"]
    market, models, seed = fc["target_market"], fc["models"], cfg["project"]["seed"]
    L = int(fc["info_lag_days"][market])
    W = wide(tidy, market)
    starts = fold_starts(cfg, W)
    preds, timing = [], []
    for i, fs in enumerate(starts):
        fe = starts[i + 1] if i + 1 < len(starts) else W.index.max() + pd.Timedelta(hours=1)
        log.info("Fold %d: %s -> %s", i, fs.date(), fe.date())
        scaler = NodeScaler(fc["target_transform"]).fit(W[W.index < fs])
        F = build_features(tidy, market, L, scaler)
        tr, te = F.ts < fs, (F.ts >= fs) & (F.ts < fe)
        cols = feature_columns(F)
        test = F.loc[te, ["ts", "node", "y_raw"]]
        out = {}

        def keep(name, ts, node, z, t0):
            out[name] = pd.DataFrame({"ts": ts, "node": node, "y_pred_z": z})
            timing.append({"model": name, "fold": i, "seconds": time.time() - t0})

        weekly = f"lag_d{7 if L <= 7 else 14}"
        for name, col in (("naive_d1", f"lag_d{L}"), ("naive_d7", weekly)):
            if name in models:
                keep(name, F.loc[te, "ts"].values, F.loc[te, "node"].values, F.loc[te, col].values, time.time())
        for name in [m for m in models if m in TABULAR]:
            t0 = time.time()
            m = make_model(name, cols, seed).fit(F.loc[tr, cols], F.loc[tr, "y"])
            keep(name, F.loc[te, "ts"].values, F.loc[te, "node"].values, m.predict(F.loc[te, cols]), t0)
        if "lightgbm" in models and fc.get("quantiles"):
            lo, hi = conformal_quantiles(F, tr, te, cols, fc["quantiles"], seed)
            for q, z in zip(fc["quantiles"], (lo, hi)):
                out[f"lgbm_q{int(q * 100)}"] = pd.DataFrame(
                    {"ts": F.loc[te, "ts"].values, "node": F.loc[te, "node"].values, "y_pred_z": z})
        if "mstl" in models:
            t0 = time.time()
            days = pd.DatetimeIndex(sorted(test.ts.dt.normalize().unique()))
            r = mstl_backtest(scaler.transform_wide(W), days, L)
            keep("mstl", r.ts.values, r.node.values, r.y_pred_z.values, t0)
        for name, d in out.items():
            d = d.merge(test, on=["ts", "node"], how="inner")
            d["y_pred"] = _by_node(d.y_pred_z.values, d.node.values, scaler.inverse)
            d["model"], d["fold"] = name, i
            preds.append(d.rename(columns={"y_raw": "y_true"}).drop(columns="y_pred_z"))
    return pd.concat(preds, ignore_index=True), pd.DataFrame(timing)


def _mase_scale(tidy, market, until) -> dict:
    W = wide(tidy, market)
    W = W[W.index < until]
    return (W - W.shift(168)).abs().mean().to_dict()


def _with_ensemble(P: pd.DataFrame) -> pd.DataFrame:
    """Predicciones puntuales más el ensamble: promedio simple de los modelos no-baseline (ponderar sobreajustaría
    tres meses de validación)."""
    pt = P[~P.model.str.startswith("lgbm_q")].copy()
    members = [m for m in pt.model.unique() if m not in BASELINES]
    ens = pt[pt.model.isin(members)].groupby(["ts", "node", "y_true", "fold"], as_index=False).y_pred.mean()
    return pd.concat([pt, ens.assign(model="ensamble")], ignore_index=True)


def _point_table(df: pd.DataFrame, scale: dict | None = None) -> pd.DataFrame:
    rows = []
    for m, g in df.groupby("model"):
        r = {"model": m, **point_metrics(g.y_true, g.y_pred)}
        if scale is not None:
            r["MASE"] = ((g.y_true - g.y_pred).abs() / g.node.map(scale)).mean()
        rows.append(r)
    t = pd.DataFrame(rows).set_index("model").rename_axis("modelo").sort_values("MAE")
    t["mejora_vs_naive_d7_%"] = 100 * (1 - t["MAE"] / t.loc["naive_d7", "MAE"])
    return t


def _dm_table(df: pd.DataFrame, ref: str) -> pd.DataFrame:
    """Diebold-Mariano sobre la serie horaria del error promedio de la zona."""
    E = df.assign(e=df.y_true - df.y_pred).pivot_table(index="ts", columns="model", values="e", aggfunc="mean").dropna()
    rows = []
    for m in E.columns.drop(ref):
        stat, p = diebold_mariano(E[ref], E[m])
        rows.append({"vs": m, "estadistico_DM": stat, "p_valor": p, "mejor_significativo_5%": bool(stat < 0 and p < 0.05)})
    return pd.DataFrame(rows).set_index("vs").sort_values("p_valor")


def _interval_table(q: pd.DataFrame, quantiles) -> pd.DataFrame:
    return pd.DataFrame([{
        "cobertura_nominal": round(quantiles[1] - quantiles[0], 2),
        "cobertura_empirica": ((q.y_true >= q.lgbm_q10) & (q.y_true <= q.lgbm_q90)).mean(),
        "ancho_medio": (q.lgbm_q90 - q.lgbm_q10).mean(),
        "pinball_q10": pinball(q.y_true, q.lgbm_q10, 0.1),
        "pinball_q90": pinball(q.y_true, q.lgbm_q90, 0.9)}])


def _quantile_frame(P: pd.DataFrame) -> pd.DataFrame:
    return P[P.model.str.startswith("lgbm_q")].pivot_table(index=["ts", "node", "y_true"], columns="model",
                                                           values="y_pred").reset_index()


def summarize_out_of_sample(P: pd.DataFrame, tidy: pd.DataFrame, cfg: dict, model: str) -> dict:
    """Resumen de la validación fuera de muestra del modelo ya elegido, frente al resto de los candidatos."""
    o = cfg["out_of_sample"]
    scale = _mase_scale(tidy, cfg["forecast"]["target_market"], o["start"])
    pt = _with_ensemble(P)
    pt["abs_e"] = (pt.y_true - pt.y_pred).abs()
    S = {"table": _point_table(pt, scale), "diebold_mariano": _dm_table(pt, model),
         "by_month": pt.assign(mes=pt.ts.dt.strftime("%Y-%m")).pivot_table(
             index="mes", columns="model", values="abs_e").rename_axis(columns=None),
         "by_hour": pt.assign(hora=pt.ts.dt.hour + 1).pivot_table(
             index="hora", columns="model", values="abs_e").rename_axis(columns=None),
         "point": pt}
    q = _quantile_frame(P)
    if {"lgbm_q10", "lgbm_q90"} <= set(q.columns):
        S["intervals"] = _interval_table(q, cfg["forecast"]["quantiles"])
    return S


def summarize(P: pd.DataFrame, tidy: pd.DataFrame, cfg: dict, timing: pd.DataFrame | None = None) -> dict:
    fc = cfg["forecast"]
    hold = pd.Timestamp(fc["backtest"]["holdout_start"])
    scale = _mase_scale(tidy, fc["target_market"], fc["backtest"]["test_start"])
    pt = _with_ensemble(P)
    pt["split"] = np.where(pt.ts < hold, "validacion", "holdout")
    pt["abs_e"] = (pt.y_true - pt.y_pred).abs()

    S = {"validation": _point_table(pt[pt.split == "validacion"], scale),
         "holdout": _point_table(pt[pt.split == "holdout"], scale)}
    best = S["validation"].index[0]
    S["best_model"] = best
    H = pt[pt.split == "holdout"]
    S["by_node"] = H.groupby(["node", "model"]).abs_e.mean().unstack().rename_axis(index="nodo", columns=None)
    S["by_hour"] = H.assign(hora=H.ts.dt.hour + 1).groupby(["hora", "model"]).abs_e.mean().unstack().rename_axis(columns=None)
    S["by_fold"] = pt.groupby(["fold", "model"]).abs_e.mean().unstack().rename_axis(columns=None)

    S["diebold_mariano"] = _dm_table(H, best)
    q = _quantile_frame(P)
    if {"lgbm_q10", "lgbm_q90"} <= set(q.columns):
        S["intervals"] = _interval_table(q[q.ts >= hold], fc["quantiles"])
    if timing is not None and len(timing):
        S["timing"] = timing.groupby("model").seconds.mean().rename("segundos_por_fold").rename_axis("modelo").to_frame()
    S["point"] = pt
    S["quantiles"] = q
    return S
