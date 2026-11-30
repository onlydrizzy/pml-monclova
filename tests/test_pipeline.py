"""Prueba de humo de punta a punta con datos sintéticos."""
import json

import yaml

from conftest import make_raw
from pml.config import ROOT
from pml.pipeline import main


def test_end_to_end(tmp_path):
    cfg = yaml.safe_load(open(ROOT / "configs" / "config.yaml"))
    make_raw("2024-06-01", "2025-02-28").to_csv(tmp_path / "raw.csv.gz", index=False)
    cfg["data"].update(raw_path=str(tmp_path / "raw.csv.gz"), processed_path=str(tmp_path / "p.parquet"))
    cfg["forecast"]["backtest"] = {"test_start": "2025-01-01", "fold_freq": "MS", "holdout_start": "2025-02-01"}
    oos = make_raw("2025-03-01", "2025-04-30", seed=1)
    oos[oos.proceso == "MDA"].to_csv(tmp_path / "oos.csv.gz", index=False)
    cfg["out_of_sample"] = {"start": "2025-03-01", "end": "2025-04-30", "raw_path": str(tmp_path / "oos.csv.gz")}
    cfg["reports_dir"] = str(tmp_path / "reports")
    yaml.safe_dump(cfg, open(tmp_path / "c.yaml", "w"))
    main(["all", "--config", str(tmp_path / "c.yaml")])
    tables = tmp_path / "reports" / "tablas"
    assert json.loads((tables / "pronostico_resumen.json").read_text())["modelo_elegido"]
    assert json.loads((tables / "fuera_de_muestra_resumen.json").read_text())["metricas"]["MAE"] > 0
