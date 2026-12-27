"""Незалежна реалізація міток напряму (вересень 2026 р.), з якою check/labels_check.py звіряє бібліотеку ml4t-engineer.

Три методи (фіксований горизонт, потрійний бар'єр з межами ±k·ATR, сканування тренду) і калібрування параметрів
за правилом 25 % на першій половині вибірки кожного активу. Дані: Yahoo Finance (^GSPC з 02.01.1990 — максимуми і
мінімуми до середини 1980-х завищені; BTC-USD з 17.09.2014), EIA RBRTE з 20.05.1987.
"""

import numpy as np, pandas as pd
from numpy.lib.stride_tricks import sliding_window_view as swv


def load():
    """Ряди трьох активів для калібрування (файли в поточній теці)."""
    s = pd.read_csv("GSPC_yahoo.csv", parse_dates=["date"])
    s = s[s.date >= "1990-01-02"]
    b = pd.read_csv("BTC-USD_yahoo.csv", parse_dates=["date"]).iloc[:-1]  # drop today's partial bar
    o = pd.read_csv("brent_eia_rbrte.csv", parse_dates=["date"])
    o["high"] = o["low"] = o["close"]
    return {"S&P 500": s.reset_index(drop=True), "BTC-USD": b.reset_index(drop=True), "Brent": o.reset_index(drop=True)}


def wilder(tr, n=14):
    """Згладжування Вайлдера (n = 14)."""
    a = np.full(len(tr), np.nan)
    a[n] = tr[1 : n + 1].mean()
    for i in range(n + 1, len(tr)):
        a[i] = ((n - 1) * a[i - 1] + tr[i]) / n
    return a


def prep(d, n=14):
    """Ціни закриття і ATR Вайлдера."""
    C, H, L = d.close.values, d.high.values, d.low.values
    Cp = np.r_[np.nan, C[:-1]]
    tr = np.nanmax(np.c_[H - L, abs(H - Cp), abs(L - Cp)], 1)
    tr[0] = np.nan
    return C, H, L, wilder(tr, n)


def tb(C, A, k, h, H=None, L=None):
    """Мітки потрійного бар'єра ±k·ATR."""
    N = len(C) - h
    t = np.arange(N)
    up = (C[:N] + k * A[:N])[:, None]
    dn = (C[:N] - k * A[:N])[:, None]
    hi = swv(C if H is None else H, h)[1 : N + 1]
    lo = swv(C if L is None else L, h)[1 : N + 1]
    hu = hi >= up
    hd = lo <= dn
    fu = np.where(hu.any(1), hu.argmax(1), h + 1)
    fd = np.where(hd.any(1), hd.argmax(1), h + 1)
    lab = np.where((fu == h + 1) & (fd == h + 1), 0, np.where(fu < fd, 1, -1))
    lab = np.where(fu == fd, np.where(fu == h + 1, 0, -1), lab)  # same bar -> lower (library rule)
    both = ((fu == fd) & (fu <= h)).mean()
    return lab, both


def fh(C, A, c, h):
    """Мітки фіксованого горизонту з нейтральною зоною."""
    N = len(C) - h
    r = C[h:] / C[:N] - 1
    band = c * np.sqrt(h) * A[:N] / C[:N]
    return np.where(r > band, 1, np.where(r < -band, -1, 0))


def ts_t(C, h):
    """max |t| over forward windows of 5..h+1 points starting at t (raw prices, as in the library)"""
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
        best = np.where(abs(t) > abs(best), t, best)
    return best


def pick(grid, share_fn, target):
    """Значення параметра з сітки, за якого частка нейтральних міток найближча до цільової."""
    sh = np.array([share_fn(g) for g in grid])
    i = np.argmin(abs(sh - target))
    return grid[i], sh[i]


rows = []
kg = np.round(np.arange(1, 8.01, 0.25), 2)
cg = np.round(np.arange(0.05, 1.001, 0.05), 2)
tg = np.round(np.arange(1, 12.01, 0.5), 1)
for name, d in load().items():
    C, H, L, A = prep(d)
    for h in [7, 14, 21]:
        for target in ([0.25, 0.40] if h == 14 else [0.25]):
            N = len(C) - h
            valid = np.arange(N) >= 15
            half = np.arange(N) < N // 2
            cal = valid & half
            rest = valid & ~half
            share = lambda lab, m: (lab[m] == 0).mean()
            k, _ = pick(kg, lambda k: share(tb(C, A, k, h)[0], cal), target)
            c, _ = pick(cg, lambda c: share(fh(C, A, c, h), cal), target)
            T = ts_t(C, h)
            tt, _ = pick(tg, lambda x: (abs(T[cal]) < x).mean(), target)
            lab_tb, both = tb(C, A, k, h)
            lab_fh = fh(C, A, c, h)
            lab_ts = np.where(abs(T) < tt, 0, np.sign(T))
            rec = dict(asset=name, h=h, target=target, k=k, c=c, t=tt)
            for m, lab in [("FH", lab_fh), ("TB", lab_tb), ("TS", lab_ts)]:
                for seg, msk in [("cal", cal), ("rest", rest)]:
                    kept = lab[msk][lab[msk] != 0]
                    rec[f"{m}_drop_{seg}"] = round(share(lab, msk), 3)
                    rec[f"{m}_up_{seg}"] = round((kept == 1).mean(), 3)
            if name != "Brent":
                lab_hl, both_hl = tb(C, A, k, h, H, L)
                rec["TB_HL_drop_cal"] = round(share(lab_hl, cal), 3)
                rec["TB_HL_bothbar"] = round(both_hl, 4)
            rows.append(rec)
    sig = pd.Series(np.log(C)).diff().rolling(14).std().values
    print(
        name,
        "sample",
        d.date.iloc[0].date(),
        "-",
        d.date.iloc[-1].date(),
        "rows",
        len(d),
        "calib end",
        d.date.iloc[(len(C) - 14) // 2].date(),
        "| median ATR/(sigma*C) =",
        round(np.nanmedian(A / (sig * C)), 2),
    )
res = pd.DataFrame(rows)
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)
print(res.to_string(index=False))
res.to_csv("calibration_results.csv", index=False)
