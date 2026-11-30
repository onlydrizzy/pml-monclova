"""Pipeline de punta a punta.

    python -m pml.pipeline all             # datos -> calidad/EDA -> pronóstico -> validación fuera de muestra
    python -m pml.pipeline forecast        # también: data, out_of_sample
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import pandas as pd

from pml import plots
from pml.config import load_config, rpath
from pml.data import load_data, load_out_of_sample, quality_report, wide

log = logging.getLogger("pml")


def _dirs(cfg):
    base = rpath(cfg, cfg.get("reports_dir", "reports"))
    (base / "tablas").mkdir(parents=True, exist_ok=True)
    (base / "figuras").mkdir(parents=True, exist_ok=True)
    return base / "tablas", base / "figuras"


def _write(df: pd.DataFrame, path: Path, floatfmt=".2f"):
    df.to_csv(path.with_suffix(".csv"))
    path.with_suffix(".md").write_text(df.to_markdown(floatfmt=floatfmt) + "\n", encoding="utf-8")


def step_data(cfg, refresh=False) -> pd.DataFrame:
    raw, tidy = load_data(cfg, refresh)
    T, F = _dirs(cfg)
    _write(quality_report(raw, tidy).rename_axis(["mercado", "nodo"]), T / "calidad_datos", ".1f")
    for m in cfg["data"]["markets"]:
        W = wide(tidy, m)
        plots.eda_overview(W, F / f"eda_{m}_series.png", f"PML {m}")
        plots.eda_heatmap(W, F / f"eda_{m}_hora_dia.png", f"Mediana del PML {m} de la zona por día y hora")
    return tidy


def step_forecast(cfg, tidy) -> dict:
    from pml.forecast.backtest import run, summarize
    T, F = _dirs(cfg)
    P, timing = run(tidy, cfg)
    S = summarize(P, tidy, cfg, timing)
    S["point"].to_parquet(T.parent / "pronostico_predicciones.parquet", index=False)
    names = {"validation": "validacion", "holdout": "holdout", "by_node": "por_nodo", "by_hour": "por_hora",
             "by_fold": "por_fold", "intervals": "intervalos", "timing": "tiempos"}
    for k, name in names.items():
        if k in S:
            _write(S[k], T / f"pronostico_{name}")
    _write(S["diebold_mariano"], T / "pronostico_diebold_mariano", ".4f")
    best, hold = S["best_model"], S["holdout"]
    plots.metric_bars(S["validation"], hold, F / "pronostico_mae_por_modelo.png")
    plots.heat_table(S["by_node"][hold.index].T, F / "pronostico_mae_nodo_modelo.png",
                     "MAE del holdout por modelo y nodo ($/MWh)")
    H = S["point"][S["point"].split == "holdout"]
    for n in sorted(H.node.unique()):
        plots.forecast_vs_actual(H, S["quantiles"], n, list(hold.index), F / f"pronostico_{n}.png")
    summary = {"modelo_elegido": best, "holdout": hold.loc[best].round(3).to_dict(),
               "validacion": S["validation"].loc[best].round(3).to_dict()}
    (T / "pronostico_resumen.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    log.info("Pronóstico listo. Modelo elegido: %s", best)
    return S


def step_out_of_sample(cfg, tidy, model: str) -> dict:
    """Evalúa el diseño ya elegido (sin cambiar nada) en el año posterior al periodo del reto."""
    import copy
    from pml.forecast.backtest import run, summarize_out_of_sample
    T, F = _dirs(cfg)
    o = cfg["out_of_sample"]
    full = load_out_of_sample(cfg, tidy)
    c = copy.deepcopy(cfg)
    c["forecast"]["backtest"].update(test_start=o["start"], holdout_start=o["start"])
    P, _ = run(full, c)
    S = summarize_out_of_sample(P, full, cfg, model)
    names = {"table": "fuera_de_muestra", "by_month": "fuera_de_muestra_por_mes", "by_hour": "fuera_de_muestra_por_hora",
             "intervals": "fuera_de_muestra_intervalos"}
    for k, name in names.items():
        if k in S:
            _write(S[k], T / name)
    _write(S["diebold_mariano"], T / "fuera_de_muestra_diebold_mariano", ".4f")
    plots.monthly_mae(S["by_month"], [model, "lightgbm", "naive_d1", "naive_d7"], F / "fuera_de_muestra_mae_mensual.png",
                      f"MAE mensual fuera de muestra ({o['start'][:7]} a {o['end'][:7]}), reentrenamiento mensual")
    summary = {"modelo": model, "periodo": [o["start"], o["end"]], "metricas": S["table"].loc[model].round(3).to_dict()}
    (T / "fuera_de_muestra_resumen.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    log.info("Validación fuera de muestra lista: MAE %s = %.1f", model, S["table"].loc[model, "MAE"])
    return S


def main(argv=None):
    p = argparse.ArgumentParser(description="Pipeline PML Monclova")
    p.add_argument("step", choices=["data", "forecast", "out_of_sample", "all"])
    p.add_argument("--config", default=None)
    p.add_argument("--refresh", action="store_true", help="reconstruye el panel procesado desde el extracto crudo")
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = load_config(a.config)
    tidy = step_data(cfg, a.refresh)
    model = None
    if a.step in ("forecast", "all"):
        model = step_forecast(cfg, tidy)["best_model"]
    if a.step in ("out_of_sample", "all"):
        if model is None:   # usa el modelo elegido en la última corrida del pronóstico
            model = json.loads((_dirs(cfg)[0] / "pronostico_resumen.json").read_text())["modelo_elegido"]
        step_out_of_sample(cfg, tidy, model)


if __name__ == "__main__":
    main()
