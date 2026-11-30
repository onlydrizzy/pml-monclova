"""Variables sin fuga de información para el pronóstico día en adelanto.

El pronóstico del día D (24 horas) se emite cuando el último día observable es D-L
(L = ``info_lag_days``: 1 para MDA, 8 para MTR). Toda variable de precio usa solo días <= D-L;
las variables de calendario del día D se conocen de antemano.
"""
from __future__ import annotations

import holidays
import numpy as np
import pandas as pd

from pml.data import wide


class NodeScaler:
    """Transformación robusta por nodo z = asinh((y - mediana) / MAD) (Uniejewski, Weron y Ziel, 2018)."""

    def __init__(self, kind: str = "asinh"):
        self.kind, self.med, self.mad = kind, {}, {}

    def fit(self, w: pd.DataFrame) -> "NodeScaler":
        for c in w:
            m = float(w[c].median())
            mad = float((w[c] - m).abs().median()) * 1.4826
            self.med[c], self.mad[c] = m, max(mad, 1e-6)
        return self

    def transform(self, y, node):
        if self.kind == "none":
            return np.asarray(y, dtype=float)
        return np.arcsinh((np.asarray(y, dtype=float) - self.med[node]) / self.mad[node])

    def inverse(self, z, node):
        if self.kind == "none":
            return np.asarray(z, dtype=float)
        return np.sinh(np.asarray(z, dtype=float)) * self.mad[node] + self.med[node]

    def transform_wide(self, w: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame({c: self.transform(w[c].values, c) for c in w}, index=w.index)


def lag_days(L: int) -> list[int]:
    weekly = [k for k in (7, 14, 21) if k >= L][:2]
    return sorted(set([L, L + 1, L + 2] + weekly))


def mx_holidays(years) -> set:
    return set(holidays.Mexico(years=list(years)).keys())


def calendar(idx: pd.DatetimeIndex) -> pd.DataFrame:
    hol = mx_holidays(range(idx.year.min(), idx.year.max() + 1))
    doy = idx.dayofyear.values
    c = pd.DataFrame(index=idx)
    c["hour"] = idx.hour
    c["dow"] = idx.dayofweek
    c["month"] = idx.month
    c["is_weekend"] = (idx.dayofweek >= 5).astype(int)
    c["is_holiday"] = pd.Index(idx.date).isin(hol).astype(int)
    for k in (1, 2):
        c[f"doy_sin{k}"] = np.sin(2 * np.pi * k * doy / 365.25)
        c[f"doy_cos{k}"] = np.cos(2 * np.pi * k * doy / 365.25)
    c["hour_sin"] = np.sin(2 * np.pi * idx.hour / 24)
    c["hour_cos"] = np.cos(2 * np.pi * idx.hour / 24)
    return c


def build_features(tidy: pd.DataFrame, market: str, L: int, scaler: NodeScaler) -> pd.DataFrame:
    """Matriz larga (ts, nodo) con objetivo transformado ``y``, objetivo original ``y_raw`` y variables <= D-L."""
    W = wide(tidy, market)
    Z = scaler.transform_wide(W)
    comps = {c: wide(tidy, market, c) for c in ("pml_ene", "pml_per", "pml_cng")}
    zone = Z.mean(axis=1)
    daily = Z.groupby(Z.index.normalize())
    dstats = {"dmean": daily.mean(), "dmax": daily.max(), "dmin": daily.min(), "dstd": daily.std()}
    dlast = Z[Z.index.hour == 23].copy()
    dlast.index = dlast.index.normalize()
    cal = calendar(Z.index)
    lags = lag_days(L)
    frames = []
    node_ids = {n: i for i, n in enumerate(sorted(Z.columns))}
    for n in Z.columns:
        z = Z[n]
        f = pd.DataFrame(index=Z.index)
        f["y"] = z
        f["y_raw"] = W[n]
        for k in lags:
            f[f"lag_d{k}"] = z.shift(24 * k)
        f["mean_7d_samehour"] = sum(z.shift(24 * (L + j)) for j in range(7)) / 7
        f["std_7d_samehour"] = pd.concat([z.shift(24 * (L + j)) for j in range(7)], axis=1).std(axis=1)
        f["zone_lag"] = zone.shift(24 * L)
        f["spread_lag"] = (z - zone).shift(24 * L)
        for c, cw in comps.items():
            f[f"{c}_lag"] = cw[n].shift(24 * L)
        day = Z.index.normalize()
        for k, s in dstats.items():
            f[f"{k}_d{L}"] = s[n].reindex(day - pd.Timedelta(days=L)).values
        f[f"last_d{L}"] = dlast[n].reindex(day - pd.Timedelta(days=L)).values
        f = f.join(cal)
        f["node"] = n
        f["node_id"] = node_ids[n]
        frames.append(f)
    F = pd.concat(frames).rename_axis("ts").reset_index()
    return F.dropna(subset=[c for c in F.columns if c.startswith("lag_d") or c == "std_7d_samehour"])


def feature_columns(F: pd.DataFrame) -> list[str]:
    return [c for c in F.columns if c not in ("ts", "y", "y_raw", "node")]
