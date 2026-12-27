"""Ознаки для обох задач розділу 3: стовпці features/{A}_X.parquet на датах вибірки, значення — сирі ознаки
features/{A}_raw.parquet без дробового диференціювання. Стандартизація за навчальною частиною з обрізанням ±10
(формула (3.3); r3.scale_fit / scale_apply) — у модулях моделей.
"""

import os, sys, numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "exp"))
from r3 import ROOT


def features_v(a):
    """Матриця ознак у порядку стовпців features/{A}_X.parquet на датах основної вибірки (сирі значення)."""
    path = os.path.join(ROOT, "features", f"{a}_X.parquet")
    R = pd.read_parquet(os.path.join(ROOT, "features", f"{a}_raw.parquet"))
    R["date"] = pd.to_datetime(R["date"])
    R = R.set_index("date")
    dates = pd.to_datetime(pd.read_parquet(path, columns=["date"])["date"])
    cols = [c for c in pd.read_parquet(path).columns if c != "date"]
    X = pd.DataFrame({c: R[c].values.astype(float).copy() for c in cols}, index=R.index).reindex(dates)
    return X.reset_index(drop=True).astype(np.float64)
