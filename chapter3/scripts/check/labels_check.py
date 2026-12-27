"""Контрольний приклад: мітки бібліотеки ml4t-engineer проти незалежної реалізації (check/calibrate_labels.py).

S&P 500, 02.01.1990–31.12.2007, h = 14, k = 2,0 (ATR, n = 14), |t| = 3,5, c = 0,25.
Запуск: python scripts/check/labels_check.py
"""

import sys, numpy as np, pandas as pd, polars as pl, warnings, datetime as dt

warnings.filterwarnings("ignore")
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # calibrate_labels.py — у цій самій теці
U = os.path.join(
    os.environ.get(
        "R2_ROOT",
        os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "chapter2")),
    ),
    "data",
    "",
)  # ряди розділу 2
r = pd.read_csv(U + "raw_GSPC_yahoo.csv", header=[0, 1], index_col=0)
r.columns = [c[0].lower() for c in r.columns]
r.index = pd.to_datetime(r.index, errors="coerce")
r = r[r.index.notna()]
r = r[(r.index >= "1990-01-02") & (r.index <= "2007-12-31")].astype(float)
import importlib.util

spec = importlib.util.spec_from_file_location(
    "cal", os.path.join(os.path.dirname(os.path.abspath(__file__)), "calibrate_labels.py")
)
src = open(spec.origin, encoding="utf-8").read().split("\nrows = []")[0]  # лише функції (до основної частини)
ns = {}
exec(src, ns)
C, H, L = r.close.values, r.high.values, r.low.values
d = pd.DataFrame({"close": C, "high": H, "low": L})
_, _, _, A = ns["prep"](d)
h, k = 14, 2.0
own_tb, _ = ns["tb"](C, A, k, h, H, L)
df = pl.DataFrame(
    {
        "timestamp": [dt.datetime(x.year, x.month, x.day) for x in r.index],
        "open": r.open.values,
        "high": H,
        "low": L,
        "close": C,
    }
)
from ml4t.engineer.labeling import atr_triple_barrier_labels, trend_scanning_labels

lib = atr_triple_barrier_labels(
    df,
    atr_tp_multiple=k,
    atr_sl_multiple=k,
    atr_period=14,
    max_holding_bars=h,
    side=1,
    price_col="close",
    timestamp_col="timestamp",
)
print("lib cols:", lib.columns)
lab = lib["label"].to_numpy()[: len(own_tb)]
m = ~np.isnan(A[: len(own_tb)]) & (np.arange(len(own_tb)) >= 15) & ~pd.isna(lab)
print(
    "TB(H/L): збіг міток",
    round((lab[m] == own_tb[m]).mean(), 4),
    "n =",
    m.sum(),
    "| частка 0: lib",
    round((lab[m] == 0).mean(), 3),
    "own",
    round((own_tb[m] == 0).mean(), 3),
)
atr_lib = lib["atr"].to_numpy() if "atr" in lib.columns else None
if atr_lib is not None:
    mm = ~np.isnan(A) & ~np.isnan(atr_lib)
    print(
        "ATR: макс. відн. розбіжність",
        float(np.nanmax(abs(atr_lib[mm] - A[mm]) / A[mm])),
        "(перші 30 днів виключено:",
        float(np.nanmax(abs(atr_lib[mm][30:] - A[mm][30:]) / A[mm][30:])),
        ")",
    )
ts = trend_scanning_labels(
    df, min_window=5, max_window=15, step=1, price_col="close", timestamp_col="timestamp", t_value_threshold=3.5
)
print("TS cols:", ts.columns)
T_own = ns["ts_t"](C, h)
lab_own = np.where(abs(T_own) < 3.5, 0, np.sign(T_own))
lab_ts = ts["label"].to_numpy()[: len(lab_own)]
lab_ts = np.where(pd.isna(lab_ts), 0, lab_ts)
print(
    "TS: збіг міток",
    round((lab_ts == lab_own).mean(), 4),
    "| частка 0/null: lib",
    round((lab_ts == 0).mean(), 3),
    "own",
    round((lab_own == 0).mean(), 3),
)
if "t_value" in ts.columns:
    tv = ts["t_value"].to_numpy()[: len(T_own)]
    mm = ~np.isnan(tv)
    print(
        "TS: кореляція t-статистик",
        round(np.corrcoef(tv[mm], T_own[mm])[0, 1], 5),
        "макс |різн.|",
        round(float(np.nanmax(abs(tv[mm] - T_own[mm]))), 4),
    )
