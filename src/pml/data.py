"""Limpieza, validación y estructuración de los datos crudos de PML."""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from datetime import date

from pml.config import rpath
from pml.extract import download

log = logging.getLogger("pml.data")
NUM = ["pml", "pml_ene", "pml_per", "pml_cng"]


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    """Filas crudas de la API -> tabla larga ordenada [market, node, ts, pml, pml_ene, pml_per, pml_cng, imputed].

    ``hora`` es hora-ending (1..24); ``ts`` es el inicio de la hora en tiempo local. La malla horaria se
    completa explícitamente; las horas faltantes se marcan y se rellenan (interpolación temporal hasta 3 h,
    si no, la misma hora de la semana anterior).
    """
    df = raw.rename(columns={"clv_nodo": "node", "proceso": "market"}).copy()
    for c in NUM:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    hour = pd.to_numeric(df["hora"], errors="coerce").clip(upper=24).astype(int)
    df["ts"] = pd.to_datetime(df["fecha"]) + pd.to_timedelta(hour - 1, unit="h")
    df = df.groupby(["market", "node", "ts"], as_index=False)[NUM].mean()
    parts = []
    for (mkt, node), g in df.groupby(["market", "node"]):
        idx = pd.date_range(g.ts.min().normalize(), g.ts.max().normalize() + pd.Timedelta(hours=23), freq="h")
        g = g.set_index("ts").reindex(idx).rename_axis("ts")
        g["imputed"] = g["pml"].isna()
        g[NUM] = g[NUM].interpolate(method="time", limit=3)
        g[NUM] = g[NUM].fillna(g[NUM].shift(168)).ffill().bfill()
        parts.append(g.reset_index().assign(market=mkt, node=node))
    return pd.concat(parts, ignore_index=True)[["market", "node", "ts", *NUM, "imputed"]]


def quality_report(raw: pd.DataFrame, tidy: pd.DataFrame) -> pd.DataFrame:
    t = tidy.assign(gap=(tidy.pml - tidy.pml_ene - tidy.pml_per - tidy.pml_cng).abs())
    rep = t.groupby(["market", "node"]).agg(
        horas=("pml", "size"), imputadas=("imputed", "sum"), minimo=("pml", "min"), mediana=("pml", "median"),
        p99=("pml", lambda s: s.quantile(0.99)), maximo=("pml", "max"),
        horas_negativas=("pml", lambda s: int((s < 0).sum())), max_desajuste_componentes=("gap", "max"))
    rep["duplicados_crudos"] = int(raw.duplicated(["proceso", "clv_nodo", "fecha", "hora"]).sum())
    return rep


def load_raw(cfg: dict) -> pd.DataFrame:
    """Extracto crudo de ``data.raw_path``; se descarga de la API si el archivo no existe."""
    d = cfg["data"]
    p = rpath(cfg, d["raw_path"])
    if not p.exists():
        log.info("No existe %s; descargando de CENACE", p)
        download(p, date.fromisoformat(d["start"]), date.fromisoformat(d["end"]), d["markets"], d["nodes"])
    return pd.read_csv(p)


def load_data(cfg: dict, refresh: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Devuelve (raw, tidy). El panel ordenado se guarda en caché como parquet."""
    raw = load_raw(cfg)
    pp = rpath(cfg, cfg["data"]["processed_path"])
    if pp.exists() and not refresh:
        return raw, pd.read_parquet(pp)
    tidy = clean(raw)
    missing = set(cfg["data"]["nodes"]) - set(tidy.node)
    if missing:
        log.warning("Nodos sin datos: %s", sorted(missing))
    pp.parent.mkdir(parents=True, exist_ok=True)
    tidy.to_parquet(pp, index=False)
    return raw, tidy


def load_out_of_sample(cfg: dict, tidy: pd.DataFrame) -> pd.DataFrame:
    """Panel ordenado del MDA desde el inicio del periodo del reto hasta ``out_of_sample.end``.

    Une el extracto del reto con el extracto posterior (``out_of_sample.raw_path``); este último se descarga de la
    API si no existe.
    """
    o, d = cfg["out_of_sample"], cfg["data"]
    p = rpath(cfg, o["raw_path"])
    if not p.exists():
        log.info("No existe %s; descargando de CENACE", p)
        download(p, date.fromisoformat(o["start"]), date.fromisoformat(o["end"]), ["MDA"], d["nodes"])
    new = clean(pd.read_csv(p))
    new = new[new.ts <= pd.Timestamp(o["end"]) + pd.Timedelta(hours=23)]
    old = tidy[(tidy.market == "MDA") & (tidy.ts < new.ts.min())]
    return pd.concat([old, new], ignore_index=True)


def wide(tidy: pd.DataFrame, market: str, col: str = "pml") -> pd.DataFrame:
    """Panel ts x nodo de un mercado."""
    w = tidy[tidy.market == market].pivot(index="ts", columns="node", values=col).sort_index()
    w.columns.name = None
    return w.asfreq("h")
