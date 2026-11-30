"""Datos sintéticos tipo PML, solo para pruebas de software (nunca se usan en resultados)."""
import numpy as np
import pandas as pd
import pytest

from pml.extract import MONCLOVA_NODES


def make_raw(start="2024-01-01", end="2025-06-30", seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, pd.Timestamp(end) + pd.Timedelta(hours=23), freq="h")
    base = 900 + 250 * np.sin(2 * np.pi * (idx.hour - 7) / 24) + 80 * (idx.dayofweek < 5)
    ar = np.zeros(len(idx))
    for i in range(1, len(idx)):
        ar[i] = 0.95 * ar[i - 1] + rng.normal(0, 40)
    rows = []
    for j, n in enumerate(MONCLOVA_NODES):
        ene = base + ar
        per = 0.03 * ene * (1 + 0.1 * j)
        cng = np.where(rng.random(len(idx)) < 0.02, rng.normal(0, 200, len(idx)), 0)
        for market, noise in (("MDA", 0), ("MTR", 60)):
            pml = ene + per + cng + rng.normal(0, noise, len(idx))
            rows.append(pd.DataFrame({"proceso": market, "clv_nodo": n, "fecha": idx.strftime("%Y-%m-%d"),
                                      "hora": idx.hour + 1, "pml": pml.round(2), "pml_ene": ene.round(2),
                                      "pml_per": per.round(2), "pml_cng": (pml - ene - per).round(2)}))
    return pd.concat(rows, ignore_index=True)


@pytest.fixture
def raw_small():
    return make_raw("2024-01-01", "2024-03-31")
