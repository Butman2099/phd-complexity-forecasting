"""Цілі прогнозу волатильності і регресори HAR (підрозділ 3.1, формули (3.10)–(3.12), (3.21), табл. 3.3).

Денна логарифмічна доходність закриття r_t = ln(C_t / C_{t−1}) — за повним рядом data/ohlc_{A}.parquet, вирівняним за
датами вибірки (рядки вибірки — дні ряду без пропусків, тому r для рядка 0 визначена).
Реалізована дисперсія на горизонті h (вперед): RV_t^(h) = (1/h) Σ_{i=1..h} r²_{t+i}, ціль y_t^(h) = ln RV_t^(h); середнє
доходностей не віднімається; для останніх h рядків ціль не визначена (NaN).
Регресори HAR (Corsi, 2009) у рядку t — лише з доходностей до t включно: ln r_t² (нижня межа r_t² — 1-й процентиль
додатних r² навчальної частини), ln RV_t^(−5), ln RV_t^(−21), RV_t^(−k) = (1/k) Σ_{i=0..k−1} r²_{t−i}.
Ціль Паркінсона (лише BTC-USD, описова перевірка): pk_t = (ln H_t / L_t)² / (4 ln 2), RV_P,t^(h) = (1/h) Σ_{i=1..h}
pk_{t+i}. Прогноз дисперсії з прогнозу ln RV: σ̂² = exp(ŷ + s²/2), s² — дисперсія залишків поза вибіркою на внутрішній
перевірці (останні 15 % навчальної частини, проміжок 21 рядок для класичних моделей і HAR, 51 — для мереж).
"""

import os, numpy as np, pandas as pd
from functools import lru_cache

ROOT = os.environ.get("R3_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
HS = (5, 14, 21)
H_MAX = 21
HAR_LAGS = (1, 5, 21)
FLOOR_Q = 1.0  # процентиль додатних r² навчальної частини — нижня межа r_t² у денній складовій HAR


@lru_cache(maxsize=8)
def _series(a):
    """(дати вибірки, C, H, L, r) — масиви довжини n (рядки вибірки)."""
    X = pd.read_parquet(os.path.join(ROOT, "features", f"{a}_X.parquet"), columns=["date"])
    d = pd.to_datetime(X["date"]).values
    O = pd.read_parquet(os.path.join(ROOT, "data", f"ohlc_{a}.parquet"))
    O["date"] = pd.to_datetime(O["date"])
    O = O.set_index("date").sort_index()
    lr = np.log(O["close"].astype(float)).diff()
    i = O.index.get_indexer(d)
    assert (i >= 0).all(), "дата вибірки відсутня в ряді цін"
    assert (np.diff(i) == 1).all(), "рядки вибірки мають бути послідовними днями ряду цін"
    C = O["close"].values[i].astype(float)
    r = lr.values[i].astype(float)
    Hh = O["high"].values[i].astype(float) if "high" in O else np.full(len(i), np.nan)
    Ll = O["low"].values[i].astype(float) if "low" in O else np.full(len(i), np.nan)
    assert np.isfinite(r).all(), "доходність не визначена для частини рядків"
    return d, C, Hh, Ll, r


def returns(a):
    """Денні лог-доходності закриття r_t на рядках вибірки."""
    return _series(a)[4]


def dates(a):
    """Дати рядків вибірки."""
    return _series(a)[0]


def _fwd_mean(x, h):
    """m_t = (1/h) Σ_{i=1..h} x_{t+i}; NaN для t > n − 1 − h."""
    from numpy.lib.stride_tricks import sliding_window_view as swv

    n = len(x)
    out = np.full(n, np.nan)
    out[: n - h] = swv(np.asarray(x, float)[1:], h).mean(
        1
    )  # вікно рядків t + 1 … t + h (пряма сума — без похибки накопичення)
    return out


def _bwd_mean(x, k):
    """m_t = (1/k) Σ_{i=0..k−1} x_{t−i}; NaN для t < k − 1."""
    from numpy.lib.stride_tricks import sliding_window_view as swv

    n = len(x)
    out = np.full(n, np.nan)
    out[k - 1 :] = swv(np.asarray(x, float), k).mean(1)  # вікно рядків t − k + 1 … t
    return out


@lru_cache(maxsize=32)
def rv_fwd(a, h):
    """RV_t^(h) за доходностями закриття (вперед, рядки t + 1 … t + h)."""
    r = returns(a)
    return _fwd_mean(r**2, h)


def target(a, h, kind="cc"):
    """(y = ln RV, RV) для горизонту h; kind = 'cc' — доходності закриття (основна ціль), 'pk' — Паркінсон (лише
    BTC-USD)."""
    if kind == "cc":
        rv = rv_fwd(a, h)
    elif kind == "pk":
        rv = rv_pk_fwd(a, h)
    else:
        raise ValueError(kind)
    with np.errstate(divide="ignore"):
        y = np.log(rv)
    y[~np.isfinite(y)] = np.nan
    return y, rv


@lru_cache(maxsize=8)
def parkinson_daily(a):
    """Денна оцінка дисперсії Паркінсона (ln H_t / L_t)² / (4 ln 2), формула (3.12); лише BTC-USD."""
    if a != "BTC":
        raise ValueError("ціль Паркінсона — лише BTC-USD (рішення Р-6)")
    _, _, Hh, Ll, _ = _series(a)
    pk = np.log(Hh / Ll) ** 2 / (4 * np.log(2))
    assert np.isfinite(pk).all() and (pk >= 0).all()
    return pk


@lru_cache(maxsize=8)
def rv_pk_fwd(a, h):
    """Середня оцінка Паркінсона на h днів уперед (ціль описової перевірки)."""
    return _fwd_mean(parkinson_daily(a), h)


@lru_cache(maxsize=32)
def rv_bwd(a, k):
    """RV_t^(−k) — середній квадрат доходностей за k рядків до t включно (наївний прогноз і регресори HAR)."""
    return _bwd_mean(returns(a) ** 2, k)


def r2_floor(a, train_rows, q=FLOOR_Q):
    """Нижня межа r_t² у денній складовій HAR: q-й процентиль додатних r² навчальних рядків."""
    r2 = returns(a)[train_rows] ** 2
    pos = r2[r2 > 0]
    return float(np.percentile(pos, q))


def har_matrix(a, floor, vix=None, kind="cc"):
    """Регресори HAR у рядках 0 … n − 1: [ln max(r_t², floor), ln RV^(−5), ln RV^(−21)] (+ ln VIX_t).
    Для kind = 'pk' (описова перевірка BTC-USD) — ті самі складові за оцінкою Паркінсона: [ln max(pk_t, floor), ln
                                                  RV_P^(−5), ln RV_P^(−21)].
    """
    x = returns(a) ** 2 if kind == "cc" else parkinson_daily(a)
    cols = [np.log(np.maximum(x, floor))] + [np.log(_bwd_mean(x, k)) for k in HAR_LAGS[1:]]
    if vix is not None:
        cols.append(np.log(np.asarray(vix, float)))
    return np.column_stack(cols)


def to_var(yhat, s2):
    """σ̂² = exp(ŷ + s²/2) (поправка логнормального зміщення)."""
    return np.exp(np.asarray(yhat, float) + 0.5 * float(s2))


def inner_split(n, gap, share=0.15):
    """Позиції внутрішньої навчальної [0; n_in − gap) і внутрішньої перевірочної [n_in; n) частин (n_in = round(n · (1 −
    share)))."""
    n_in = int(round(n * (1 - share)))
    tr = np.arange(0, max(n_in - gap, 10))
    va = np.arange(n_in, n)
    return tr, va


def describe(before_test=True):
    """Статистики цілей за горизонтами (перевірка; до фіксації протоколу — лише рядки до початку тесту:
    ціль рядка t < початок тесту − h не використовує доходностей тесту)."""
    import sys

    sys.path.insert(0, os.path.join(ROOT, "scripts", "exp_d"))
    sys.path.insert(0, os.path.join(ROOT, "scripts", "exp"))
    from wf import bounds

    out = []
    for a in ("SPX", "BTC", "BRENT"):
        r = returns(a)
        ts = bounds(a)[1]
        for h in HS:
            y, rv = target(a, h)
            if before_test:
                y, rv = y[: ts - h], rv[: ts - h]
                r = returns(a)[:ts]
            m = np.isfinite(y)
            out.append(
                dict(
                    asset=a,
                    h=h,
                    n=int(m.sum()),
                    n_nan=int((~m).sum()),
                    mean_y=float(np.nanmean(y)),
                    sd_y=float(np.nanstd(y)),
                    min_rv=float(np.nanmin(rv)),
                    ann_vol=float(np.sqrt(np.nanmean(rv) * (365 if a == "BTC" else 252))),
                    ac1_y=float(pd.Series(y).autocorr(1)),
                    ac_h_y=float(pd.Series(y).autocorr(h)),
                )
            )
        out[-1]["zero_returns"] = int((r == 0).sum())
    return pd.DataFrame(out)


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    print(describe().round(4).to_string(index=False))
