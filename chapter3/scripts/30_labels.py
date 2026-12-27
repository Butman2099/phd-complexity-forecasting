"""Мітки напряму для h = 14 (файл labels/{A}_labels.parquet, який зчитують і фіксують протоколи v2.0 і v3.0).

Методи: фіксований горизонт з нейтральною зоною, потрійний бар'єр з межами ±k·ATR (дотик за закриттям) і сканування
тренду; калібрування за правилом 25 % на мітках, що завершуються до першого валідаційного відрізка. Мітки основного
варіанта будує бібліотека ml4t-engineer зі звіркою з власною реалізацією. Мітки для всіх п'яти горизонтів, на яких
навчено остаточні моделі, будує uni/u10_labels.py тими самими методами.
Вихід: labels/{A}_labels.parquet, labels/calibration.csv, labels/label_stats.csv.
Запуск: python scripts/30_labels.py
"""

import sys, json, numpy as np, pandas as pd, polars as pl, warnings, logging, datetime as dt

warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)
from numpy.lib.stride_tricks import sliding_window_view as swv

sys.path.insert(0, "scripts")
from common import *
from ml4t.engineer.labeling import triple_barrier_labels, trend_scanning_labels
from ml4t.engineer.config import LabelingConfig


def atr_wilder(o, n=14):
    """Середній істинний діапазон Вайлдера (n = 14), формула (3.4)."""
    C, Hh, Ll = o.close.values, o.high.values, o.low.values
    Cp = np.r_[np.nan, C[:-1]]
    tr = np.nanmax(np.c_[Hh - Ll, np.abs(Hh - Cp), np.abs(Ll - Cp)], 1)
    tr[0] = np.nan
    a = np.full(len(tr), np.nan)
    a[n] = np.nanmean(tr[1 : n + 1])
    for i in range(n + 1, len(tr)):
        a[i] = ((n - 1) * a[i - 1] + tr[i]) / n
    return a


def lab_fh(C, A, c, h):
    """Мітки фіксованого горизонту з нейтральною зоною ±c·√h·ATR/C (формула (3.5))."""
    N = len(C) - h
    r = C[h:] / C[:N] - 1
    band = c * np.sqrt(h) * A[:N] / C[:N]
    out = np.where(r > band, 1, np.where(r < -band, -1, 0)).astype(float)
    return np.r_[out, np.full(h, np.nan)]


def lab_tb(C, A, k, h):
    """Мітки потрійного бар'єра ±k·ATR, дотик за закриттям, вертикальний бар'єр h (формула (3.6))."""
    N = len(C) - h
    up = (C[:N] + k * A[:N])[:, None]
    dn = (C[:N] - k * A[:N])[:, None]
    P = swv(C, h + 1)[:N, 1:]  # C_{t+1..t+h}
    hu, hd = P >= up, P <= dn
    fu = np.where(hu.any(1), hu.argmax(1), h + 1)
    fd = np.where(hd.any(1), hd.argmax(1), h + 1)
    lab = np.where((fu == h + 1) & (fd == h + 1), 0, np.where(fu < fd, 1, -1)).astype(float)
    tend = np.minimum(np.minimum(fu, fd), h)  # кількість рядків до завершення мітки (0..h-1) +1
    return np.r_[lab, np.full(h, np.nan)], np.r_[tend + 1, np.full(h, np.nan)]


def tstat_max(C, h):
    """Сканування тренду: t-статистика нахилу з найбільшим |t| за вікнами 5…h + 1 (формули (3.7)–(3.8))."""
    N = len(C) - h
    best = np.zeros(N)
    for w in range(5, h + 2):
        Y = swv(C, w)[:N]
        x = np.arange(w)
        xm = x - x.mean()
        Sxx = (xm**2).sum()
        beta = (Y - Y.mean(1, keepdims=True)) @ xm / Sxx
        res = Y - Y.mean(1, keepdims=True) - beta[:, None] * xm
        se = np.sqrt((res**2).sum(1) / (w - 2) / Sxx)
        t = np.where(se > 0, beta / se, 0)
        best = np.where(np.abs(t) > np.abs(best), t, best)
    return np.r_[best, np.full(h, np.nan)]


def pick(grid, fn, target):
    """Значення параметра з сітки, за якого частка нейтральних міток найближча до цільової (правило 25 %)."""
    sh = np.array([fn(g) for g in grid])
    i = int(np.argmin(np.abs(sh - target)))
    return float(grid[i]), float(sh[i])


KG = np.round(np.arange(1, 8.001, 0.25), 2)
CG = np.round(np.arange(0.05, 1.501, 0.05), 2)
TG = np.round(np.arange(1, 12.01, 0.5), 1)
VARIANTS = [(14, 0.25), (14, 0.40), (7, 0.25), (21, 0.25)]
cal_rows, stat_rows = [], []
for a in ASSETS:
    o = pd.read_parquet(f"data/ohlc_{a}.parquet")
    o["date"] = pd.to_datetime(o["date"])
    o = o.set_index("date")
    o = o[o.index <= END]
    if a == "SPX":
        o = o[o.index >= "1989-06-01"]  # High/Low до середини 1980-х ненадійні; ATR рахується з 06.1989
    C = o.close.values
    A = atr_wilder(o)
    X = pd.read_parquet(f"features/{a}_X.parquet")
    S = pd.DatetimeIndex(X["date"])
    info = json.load(open(f"features/sample_{a}.json"))
    pos = o.index.get_indexer(S)
    assert (pos >= 0).all()
    fvs = pd.Timestamp(info["first_val_start"])
    fvs_pos = o.index.get_loc(fvs)
    out = pd.DataFrame({"date": S, "close": C[pos], "atr": A[pos]})
    for h, target in VARIANTS:
        cal = np.zeros(len(C), bool)
        cal[pos] = True
        cal &= np.arange(len(C)) + h < fvs_pos  # мітка завершується до першого валідаційного відрізка
        share = lambda lab: float(np.mean(lab[cal] == 0))
        k, sk = pick(KG, lambda k: share(lab_tb(C, A, k, h)[0]), target)
        c, sc = pick(CG, lambda c: share(lab_fh(C, A, c, h)), target)
        T = tstat_max(C, h)
        tt, st = pick(TG, lambda x: float(np.mean(np.abs(T[cal]) < x)), target)
        cal_rows.append(
            dict(
                asset=a,
                h=h,
                target=target,
                k=k,
                c=c,
                t=tt,
                share_TB=round(sk, 3),
                share_FH=round(sc, 3),
                share_TS=round(st, 3),
                n_cal=int(cal.sum()),
                cal_end=str(o.index[fvs_pos - 1].date()),
            )
        )
        tag = f"{h}_{int(target * 100)}"
        out[f"FH_{tag}"] = lab_fh(C, A, c, h)[pos]
        tbl, tend = lab_tb(C, A, k, h)
        out[f"TB_{tag}"] = tbl[pos]
        out[f"TBend_{tag}"] = tend[pos]
        out[f"TS_{tag}"] = np.where(np.abs(T) < tt, 0, np.sign(T))[pos]
        print(
            a,
            h,
            target,
            "k",
            k,
            "c",
            c,
            "|t|",
            tt,
            "частки на відрізку калібрування:",
            round(sk, 3),
            round(sc, 3),
            round(st, 3),
        )
    # фіксований горизонт без нейтральної зони (0 % відкинутих; відкидаються лише r = 0)
    out["FH_14_0"] = lab_fh(C, A, 0.0, 14)[pos]
    # --- основний варіант бібліотекою (звірка)
    cr = [r for r in cal_rows if r["asset"] == a and r["h"] == 14 and r["target"] == 0.25][0]
    df = pl.DataFrame(
        {
            "timestamp": [dt.datetime(x.year, x.month, x.day) for x in o.index],
            "close": C,
            "ub": cr["k"] * A / C,
            "lb": cr["k"] * A / C,
        }
    ).filter(pl.col("ub").is_finite())
    cfg = LabelingConfig.triple_barrier(upper_barrier="ub", lower_barrier="lb", max_holding_period=14, side=1)
    lib = (
        triple_barrier_labels(df, cfg, price_col="close", timestamp_col="timestamp").to_pandas().set_index("timestamp")
    )
    lib_tb = lib["label"].reindex(S).values
    ts = (
        trend_scanning_labels(
            pl.DataFrame({"timestamp": [dt.datetime(x.year, x.month, x.day) for x in o.index], "close": C}),
            min_window=5,
            max_window=15,
            step=1,
            price_col="close",
            timestamp_col="timestamp",
            t_value_threshold=cr["t"],
        )
        .to_pandas()
        .set_index("timestamp")
    )
    lib_ts = ts["label"].reindex(S).fillna(0).values
    m = ~np.isnan(out["TB_14_25"].values)
    chk = dict(
        TB_agree=float(np.mean(lib_tb[m] == out["TB_14_25"].values[m])),
        TS_agree=float(np.mean(lib_ts[m] == out["TS_14_25"].values[m])),
    )
    print(a, "звірка з бібліотекою:", chk)
    cr.update(chk)
    out.to_parquet(f"labels/{a}_labels.parquet")
    # --- статистика: частки відкинутих і баланс класів за частинами вибірки
    ts_pos, folds = split_bounds(len(S), a)
    parts = {
        "навчання до 1-го відрізка": slice(0, folds[0][0]),
        "валідаційні відрізки": slice(folds[0][0], ts_pos),
        "відкладений тест": slice(ts_pos, len(S)),
    }
    for col in [c for c in out.columns if c[:2] in ("FH", "TB", "TS") and not c.startswith("TBend")]:
        for pn, sl in parts.items():
            v = out[col].values[sl]
            v = v[~np.isnan(v)]
            stat_rows.append(
                dict(
                    asset=a,
                    label=col,
                    part=pn,
                    n=len(v),
                    drop=round(float(np.mean(v == 0)), 3),
                    up=round(float(np.mean(v[v != 0] == 1)), 3),
                    n_kept=int((v != 0).sum()),
                )
            )
pd.DataFrame(cal_rows).to_csv("labels/calibration.csv", index=False)
pd.DataFrame(stat_rows).to_csv("labels/label_stats.csv", index=False)
