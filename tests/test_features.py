import numpy as np
import pandas as pd

from pml.data import clean, wide
from pml.evaluation import diebold_mariano
from pml.features import NodeScaler, build_features

NODE = "06MON-115"


def test_clean_builds_full_hourly_grid(raw_small):
    tidy = clean(raw_small.drop(raw_small.index[5:8]))
    assert tidy.groupby(["market", "node"]).size().nunique() == 1
    assert tidy.imputed.sum() == 3 and tidy.pml.notna().all()


def test_features_use_only_information_up_to_d_minus_L(raw_small):
    tidy = clean(raw_small)
    W = wide(tidy, "MDA")
    for L in (1, 8):
        F = build_features(tidy, "MDA", L, NodeScaler("none").fit(W))
        g = F[F.node == NODE].set_index("ts")
        t = g.index[500]
        assert np.isclose(g.at[t, f"lag_d{L}"], W.at[t - pd.Timedelta(days=L), NODE])
        d = (t - pd.Timedelta(days=L)).normalize()
        assert np.isclose(g.at[t, f"dmax_d{L}"], W.loc[d:d + pd.Timedelta(hours=23), NODE].max())


def test_scaler_roundtrip(raw_small):
    W = wide(clean(raw_small), "MTR")
    s = NodeScaler("asinh").fit(W)
    assert np.allclose(s.inverse(s.transform(W[NODE].values, NODE), NODE), W[NODE].values)


def test_diebold_mariano_detects_better_model():
    rng = np.random.default_rng(0)
    stat, p = diebold_mariano(rng.normal(0, 1, 2000), rng.normal(0, 2, 2000))
    assert stat < 0 and p < 0.01
