"""Modelos tabulares globales: un solo modelo para los nueve nodos, con el nodo como variable."""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

CATEGORICAL = ["hour", "dow", "node_id", "month"]
TABULAR = {"ridge", "lightgbm"}


def make_model(name: str, cols: list[str], seed: int = 42, quantile: float | None = None):
    if name == "ridge":
        num = [c for c in cols if c not in CATEGORICAL]
        pre = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), [c for c in CATEGORICAL if c in cols]),
                                 ("num", StandardScaler(), num)])
        return make_pipeline(pre, RidgeCV(alphas=np.logspace(-3, 3, 13)))
    if name == "lightgbm":
        loss = dict(objective="quantile", alpha=quantile) if quantile else dict(objective="l1")
        return lgb.LGBMRegressor(n_estimators=800, learning_rate=0.03, num_leaves=63, min_child_samples=30,
                                 subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                                 random_state=seed, verbose=-1, **loss)
    raise ValueError(f"Modelo desconocido: {name}")
