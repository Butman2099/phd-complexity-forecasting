"""Початок вибірки і матриця ознак features/{A}_X.parquet, яку зчитують і фіксують протоколи v2.0 і v3.0.

Остаточні моделі використовують сирі ознаки (vol/prepv.py), а цей скрипт визначає перший день вибірки і склад стовпців.
Для кожної ознаки обирається порядок дробового диференціювання d_j на навчальному відрізку перед першим валідаційним
відрізком (ADF з лагами за AIC, p < 0,05, сітка 0…1 з кроком 0,05, поріг ваг 10⁻⁴; перевірки KPSS і ADF з лагом W),
глибина історії D_j = W_j + K_j − 1 і буфер max D_j + L − 1.
Вихід: features/{A}_X.parquet, features/ffd_meta.csv, features/sample_{A}.json.
Запуск: python scripts/21_ffd.py
"""

import sys, json, numpy as np, pandas as pd, warnings

warnings.filterwarnings("ignore")
from statsmodels.tsa.stattools import adfuller, kpss

sys.path.insert(0, "scripts")
from common import *

FL = pd.read_csv("features/feature_list.csv")


def choose_d(x):
    """Найменший порядок d із сітки, за якого ряд після дробового диференціювання стаціонарний за ADF."""
    x = x[~np.isnan(x)]
    for d in D_GRID:
        y, K = ffd(x, d)
        y = y[~np.isnan(y)]
        if len(y) < 300:
            continue
        p = adfuller(y, autolag="AIC")[1]
        if p < 0.05:
            return d, K, p
    return np.nan, np.nan, np.nan


meta, out = [], {}
for a in ASSETS:
    R = pd.read_parquet(f"features/{a}_raw.parquet").set_index("date")
    cols = list(R.columns)
    # прохід 1: межа першого валідаційного відрізка за рядками без дробового диференціювання
    fvs = None
    for it in range(3):
        if fvs is None:
            d0 = sample_dates(R, a)
        ts, folds = split_bounds(len(d0), a)
        fvs_new = d0[folds[0][0]]
        if fvs is not None and fvs_new == fvs:
            break
        fvs = fvs_new
        seg = R[(R.index >= LABEL_START[a]) & (R.index < fvs)]
        dsel = {c: choose_d(seg[c].values.astype(float)) for c in cols}
        X = pd.DataFrame(index=R.index)
        for c in cols:
            X[c], _ = ffd(R[c].values.astype(float), dsel[c][0] if not np.isnan(dsel[c][0]) else 1.0)
        d0 = sample_dates(X, a)
        print(
            a,
            "ітерація",
            it,
            "перший валідаційний відрізок з",
            fvs.date(),
            "| рядків вибірки",
            len(d0),
            "з",
            d0[0].date(),
        )
    ts, folds = split_bounds(len(d0), a)
    info = dict(
        asset=a,
        sample_start=str(d0[0].date()),
        sample_end=str(d0[-1].date()),
        n_rows=len(d0),
        first_val_start=str(d0[folds[0][0]].date()),
        test_start=str(d0[ts].date()),
        d_segment=[LABEL_START[a], str(fvs.date())],
    )
    # перевірки й мета
    seg = R[(R.index >= LABEL_START[a]) & (R.index < fvs)]
    for c in cols:
        d, K, p = dsel[c]
        x = seg[c].dropna().values.astype(float)
        try:
            kp = kpss(x, regression="c", nlags="auto")[1]
        except Exception:
            kp = np.nan
        wj = int(FL[(FL.asset == a) & (FL.feature == c)].W.iloc[0])
        y, _ = ffd(R[c].values.astype(float), d if not np.isnan(d) else 1.0)
        m = ~np.isnan(y) & ~np.isnan(R[c].values)
        corr = np.corrcoef(R[c].values[m], y[m])[0, 1] if d > 0 else 1.0
        meta.append(
            dict(
                asset=a,
                feature=c,
                group=FL[(FL.asset == a) & (FL.feature == c)].group.iloc[0],
                family=FL[(FL.asset == a) & (FL.feature == c)].family.iloc[0],
                W=wj,
                d=d,
                K=K,
                D=wj + (K if not np.isnan(K) else 1) - 1,
                adf_p=round(p, 4),
                adf_p_level=round(adfuller(x, autolag="AIC")[1], 4),
                kpss_p_level=round(kp, 3),
                corr_with_level=round(corr, 3),
                n_seg=len(x),
            )
        )
    X.loc[d0].reset_index().to_parquet(f"features/{a}_X.parquet")
    M = pd.DataFrame([r for r in meta if r["asset"] == a])
    Dmax = int(M.D.max())
    info.update(
        D_max=Dmax,
        D_max_feature=M.loc[M.D.idxmax(), "feature"],
        gap=Dmax + L_SEQ - 1,
        n_ffd=int((M.d > 0).sum()),
        ffd_features=M[M.d > 0][["feature", "d", "K"]].values.tolist(),
    )
    json.dump(info, open(f"features/sample_{a}.json", "w"), ensure_ascii=False, indent=1, default=str)
    print(json.dumps(info, ensure_ascii=False, default=str))
pd.DataFrame(meta).to_csv("features/ffd_meta.csv", index=False)
