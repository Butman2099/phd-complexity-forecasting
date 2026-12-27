"""Протокол v3.0, крок 1: мітки напряму для горизонтів h = 5, 14, 21, 42, 63 (підрозділ 3.1, формули (3.4)–(3.9),
табл. 3.2, рис. 3.2).

Методи — як у 30_labels.py: фіксований горизонт з нейтральною зоною ±c·√h·ATR/C, потрійний бар'єр з межами ±k·ATR
(дотик за закриттям, вертикальний бар'єр h), сканування тренду (max |t| нахилу за вікнами 5…h + 1).
Калібрування — правило 25 %: частка нейтральних міток 25 % на мітках, останню ціну яких взято не пізніше 13.07.2012 /
15.03.2021 / 07.08.2012 (S&P 500 / BTC-USD / Brent). Для S&P 500 і Brent цей відрізок лежить у навчальній частині
першого валідаційного відрізка; для BTC-USD останні 19–77 рядків відрізка калібрування (залежно від h) потрапляють у
буфер 301 рядок перед першим валідаційним відрізком (21.10.2021), тобто до оцінювання.
Сітка однакова для всіх п'яти горизонтів: c — крок 0,01; |t| — 0,1; k — 0,05 з уточненням кроком 0,01 навколо
найкращого значення; вибране значення не на межі сітки (перевіряється).
Мітка рядка t визначається за цінами t + 1 … t + h повного ряду; обмеження «t + h у межах вибірки» застосовує
завантажувач (uni.py), файл містить усі мітки.
Вихід: labels/u3/{A}_labels_u.parquet (FH_h, TB_h, TBend_h, TS_h), labels/u3/calibration_u.csv,
labels/u3/label_stats_u.csv (частки нейтральних і баланс класів за частинами — лише до початку тесту).
Запуск: python scripts/uni/u10_labels.py
"""

import os, sys, json, numpy as np, pandas as pd
from numpy.lib.stride_tricks import sliding_window_view as swv

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "scripts", "exp_d"))
sys.path.insert(0, os.path.join(ROOT, "scripts", "exp"))
os.chdir(ROOT)
from common import ASSETS, END
from wf import bounds

HS_U = (5, 14, 21, 42, 63)
TARGET = 0.25
OUT = os.path.join(ROOT, "labels", "u3")
os.makedirs(OUT, exist_ok=True)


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
    P = swv(C, h + 1)[:N, 1:]
    hu, hd = P >= up, P <= dn
    fu = np.where(hu.any(1), hu.argmax(1), h + 1)
    fd = np.where(hd.any(1), hd.argmax(1), h + 1)
    lab = np.where((fu == h + 1) & (fd == h + 1), 0, np.where(fu < fd, 1, -1)).astype(float)
    tend = np.minimum(np.minimum(fu, fd), h)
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
    return float(grid[i]), float(sh[i]), (i == 0 or i == len(grid) - 1)


# одна сітка для всіх горизонтів
KG = np.round(np.arange(0.25, 20.001, 0.05), 2)
CG = np.round(np.arange(0.01, 3.001, 0.01), 2)
TG = np.round(np.arange(0.5, 40.01, 0.1), 1)

cal_rows, stat_rows, checks = [], [], {}
for a in ASSETS:
    o = pd.read_parquet(f"data/ohlc_{a}.parquet")
    o["date"] = pd.to_datetime(o["date"])
    o = o.set_index("date")
    o = o[o.index <= END]
    if a == "SPX":
        o = o[o.index >= "1989-06-01"]
    C = o.close.values
    A = atr_wilder(o)
    X = pd.read_parquet(f"features/{a}_X.parquet", columns=["date"])
    S = pd.DatetimeIndex(X["date"])
    info = json.load(open(f"features/sample_{a}.json"))
    pos = o.index.get_indexer(S)
    assert (pos >= 0).all()
    fvs_pos = o.index.get_loc(pd.Timestamp(info["first_val_start"]))
    old = pd.read_parquet(f"labels/{a}_labels.parquet")
    out = pd.DataFrame({"date": S, "close": C[pos], "atr": A[pos]})
    for h in HS_U:
        cal = np.zeros(len(C), bool)
        cal[pos] = True
        cal &= np.arange(len(C)) + h < fvs_pos
        share = lambda lab: float(np.mean(lab[cal] == 0))
        k, sk, ek = pick(KG, lambda k: share(lab_tb(C, A, k, h)[0]), TARGET)
        k, sk, _ = pick(
            np.round(np.arange(max(0.25, k - 0.05), k + 0.0501, 0.01), 2),
            lambda k: share(lab_tb(C, A, k, h)[0]),
            TARGET,
        )  # уточнення кроком 0,01
        c, sc, ec = pick(CG, lambda c: share(lab_fh(C, A, c, h)), TARGET)
        T = tstat_max(C, h)
        tt, st, et = pick(TG, lambda x: float(np.mean(np.abs(T[cal]) < x)), TARGET)
        assert not (ek or ec or et), f"{a} h={h}: вибране значення на межі сітки (k {ek}, c {ec}, t {et})"
        cal_rows.append(
            dict(
                asset=a,
                h=h,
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
        out[f"FH_{h}"] = lab_fh(C, A, c, h)[pos]
        tbl, tend = lab_tb(C, A, k, h)
        out[f"TB_{h}"] = tbl[pos]
        out[f"TBend_{h}"] = tend[pos]
        out[f"TS_{h}"] = np.where(np.abs(T) < tt, 0, np.sign(T))[pos]
        if h in (14, 21):  # порівняння з мітками 30_labels.py (сітка з більшим кроком)
            for m in ("FH", "TB", "TS"):
                x, y = out[f"{m}_{h}"].values, old[f"{m}_{h}_25"].values
                ok = ~np.isnan(x) & ~np.isnan(y)
                ok &= np.arange(len(x)) + h < bounds(a)[1]  # лише рядки, мітки яких завершуються до початку тесту
                assert np.array_equal(np.isnan(x), np.isnan(y))
                checks[f"{a}_{m}_{h}"] = round(float(np.mean(x[ok] == y[ok])), 4)
        print(a, h, "k", k, "c", c, "|t|", tt, "частки:", round(sk, 3), round(sc, 3), round(st, 3), flush=True)
    out.to_parquet(os.path.join(OUT, f"{a}_labels_u.parquet"), index=False)
    # статистика за частинами схеми 80 / 20 — лише рядки, мітки яких завершуються до початку тесту
    n, ts, folds = bounds(a)
    parts = {"навчання до 1-го відрізка": (0, folds[0][0]), "валідаційні відрізки": (folds[0][0], ts)}
    for h in HS_U:
        for m in ("FH", "TB", "TS"):
            v_all = out[f"{m}_{h}"].values
            for pn, (s0, s1) in parts.items():
                idx = np.arange(s0, s1)
                idx = idx[idx + h < ts]
                v = v_all[idx]
                v = v[~np.isnan(v)]
                stat_rows.append(
                    dict(
                        asset=a,
                        h=h,
                        label=m,
                        part=pn,
                        n=len(v),
                        drop=round(float(np.mean(v == 0)), 3),
                        up=round(float(np.mean(v[v != 0] == 1)), 3),
                        n_kept=int((v != 0).sum()),
                    )
                )
pd.DataFrame(cal_rows).to_csv(os.path.join(OUT, "calibration_u.csv"), index=False)
pd.DataFrame(stat_rows).to_csv(os.path.join(OUT, "label_stats_u.csv"), index=False)
json.dump(checks, open(os.path.join(OUT, "checks_u.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(pd.DataFrame(cal_rows).to_string(index=False))
