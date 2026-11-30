"""MSTL (estacionalidad diaria + semanal, tendencia ETS) por nodo, con statsforecast.

Protocolo día en adelanto: para cada día objetivo D el modelo ve datos hasta D-L, pronostica 24·L horas
y se conservan las últimas 24 (día D). El modelo se ajusta una vez por fold y su estado se actualiza
con las observaciones nuevas (``refit=False``), igual que operaría en producción.
"""
from __future__ import annotations

import pandas as pd
from statsforecast import StatsForecast
from statsforecast.models import MSTL, AutoETS


def mstl_backtest(Z: pd.DataFrame, test_days: pd.DatetimeIndex, L: int, window_days: int = 56) -> pd.DataFrame:
    """Z: panel ancho transformado (ts x nodo). Devuelve [ts, node, y_pred_z]."""
    end = test_days.max() + pd.Timedelta(hours=23)
    start = test_days.min() - pd.Timedelta(days=L + window_days)
    df = (Z.loc[start:end].reset_index().melt(id_vars="ts", var_name="unique_id", value_name="y")
          .rename(columns={"ts": "ds"}))
    model = MSTL(season_length=[24, 168], trend_forecaster=AutoETS(model="ZZN"), alias="mstl")
    cv = StatsForecast(models=[model], freq="h", n_jobs=-1).cross_validation(
        df=df, h=24 * L, step_size=24, n_windows=len(test_days), refit=False)
    cv = cv[(cv.ds - cv.cutoff) > pd.Timedelta(hours=24 * (L - 1))]
    return cv.rename(columns={"unique_id": "node", "ds": "ts", "mstl": "y_pred_z"})[["ts", "node", "y_pred_z"]]
