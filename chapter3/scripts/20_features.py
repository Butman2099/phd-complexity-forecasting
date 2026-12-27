"""Простір ознак (підрозділ 3.1, табл. 3.1): технічні (T, 35), екзогенні (E, 11 / 16 / 12) і 78 індикаторів складності
(C).

Усі ознаки дня t обчислюються лише з даних до t включно (перевіряє check/leak_check.py); W_j — глибина історії ознаки j
(для буфера (3.24)). Індикатори складності — ряди розділу 2 (R2_ROOT/indicators).
Вихід: features/{A}_raw.parquet (дата і сирі ознаки), features/feature_list.csv (назва, група, родина, W_j).
Запуск: python scripts/20_features.py
"""

import sys, numpy as np, pandas as pd, polars as pl, warnings, logging

warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)
sys.path.insert(0, "scripts")
from common import *
from ml4t.engineer import compute_features


def load_close(a):
    """Ціни закриття активу (data/ohlc_*.parquet)."""
    d = pd.read_parquet(f"data/ohlc_{a}.parquet")
    d["date"] = pd.to_datetime(d["date"])
    return d.set_index("date")["close"]


CLOSE = {a: load_close(a) for a in ASSETS}
EXO = pd.read_parquet("data/exo.parquet")
EXO["date"] = pd.to_datetime(EXO["date"])
EXO = EXO.set_index("date")


def technical(c):
    """36 технічних ознак з ціни закриття. Повертає DataFrame і словник вікон W_j (днів історії)."""
    lr = np.log(c).diff()
    F, W = {}, {}

    def put(n, s, w):
        F[n] = s
        W[n] = w

    for h in (1, 5, 10, 21, 63):
        put(f"ret_{h}", np.log(c).diff(h), h + 1)
    df = pl.DataFrame(
        {
            "timestamp": c.index.values,
            "open": c.values,
            "high": c.values,
            "low": c.values,
            "close": c.values,
            "volume": np.zeros(len(c)),
        }
    )
    spec = [
        ("rsi", {"period": 14}, "rsi_14", 15),
        ("ppo", {}, "ppo", 27),
        ("cmo", {}, "cmo_14", 15),
        ("stochrsi", {}, "stochrsi", 20),
        ("trix", {}, "trix_30", 90),
        ("trend_intensity_index", {}, "tii_30", 60),
        ("ulcer_index", {}, "ulcer_14", 28),
        ("volatility_of_volatility", {"annualize": False}, "volvol_20", 41),
        ("volatility_percentile_rank", {}, "vol_prank", 272),
        ("fractal_efficiency", {}, "eff_ratio_10", 11),
    ]
    for name, par, col, w in spec:
        out = compute_features(df, [{"name": name, "params": par}]).to_pandas()
        put(col, pd.Series(out[name].values, index=c.index), w)
    k = compute_features(df, [{"name": "kama", "params": {}}]).to_pandas()["kama"].values
    put("kama_ratio", c / pd.Series(k, index=c.index) - 1, 60)
    s = (
        compute_features(df, [{"name": "linearreg_slope", "params": {"timeperiod": 21}}])
        .to_pandas()["linearreg_slope"]
        .values
    )
    put("lr_slope_21", pd.Series(s, index=c.index) / c, 21)
    for p in (21, 63, 200):
        put(f"sma_ratio_{p}", c / c.rolling(p).mean() - 1, p)
    hi, lo = c.rolling(20).max(), c.rolling(20).min()
    put("donch_pos_20", (c - lo) / (hi - lo), 20)
    put("dd_252", c / c.rolling(252).max() - 1, 252)
    m20, s20 = c.rolling(20).mean(), c.rolling(20).std()
    put("bb_pctb", (c - (m20 - 2 * s20)) / (4 * s20), 20)
    put("bb_width", 4 * s20 / m20, 20)
    for p in (5, 21, 63):
        put(f"rv_{p}", lr.rolling(p).std(), p + 1)
    put("ewm_vol_20", lr.ewm(span=20, adjust=False).std(), 60)
    put("vol_ratio_5_63", lr.rolling(5).std() / lr.rolling(63).std(), 64)
    put("skew_63", lr.rolling(63).skew(), 64)
    put("kurt_63", lr.rolling(63).kurt(), 64)
    put("ac1_63", lr.rolling(63).apply(lambda v: pd.Series(v).autocorr(1), raw=True), 64)
    put("downdev_63", lr.clip(upper=0).pow(2).rolling(63).mean().pow(0.5), 64)
    put("mdd_63", (c / c.rolling(63).max() - 1).rolling(63).min(), 126)
    put("logP", np.log(c), 1)  # рівень ціни — кандидат на дробове диференціювання
    return pd.DataFrame(F), W


def asof(src, dates, strict):
    """Значення src на кожну дату з dates: останнє відоме до дати (strict=True) або не пізніше дати (False)."""
    s = src.dropna().sort_index()
    left = pd.DataFrame({"date": pd.DatetimeIndex(dates).astype("datetime64[ns]")})
    right = pd.DataFrame({"sd": pd.DatetimeIndex(s.index).astype("datetime64[ns]"), "v": s.values})
    m = pd.merge_asof(left, right, left_on="date", right_on="sd", direction="backward", allow_exact_matches=not strict)
    return pd.Series(m["v"].values, index=dates)


def exogenous(a, dates):
    """Екзогенні ознаки. Ряди, закриття яких настає пізніше за закриття активу (усі для S&P 500 і Brent), беруться з
    попереднього дня."""
    strict = a in ("SPX", "BRENT")
    F, W = {}, {}

    def put(n, s, w):
        F[n] = s
        W[n] = w

    vix, dxy, tnx, irx = (EXO[k] for k in ("VIX", "DXY", "TNX", "IRX"))
    put("vix", asof(vix, dates, strict), 1)
    put("vix_chg_5", asof(np.log(vix).diff(5), dates, strict), 6)
    put("dxy_log", asof(np.log(dxy), dates, strict), 1)
    put("dxy_ret_21", asof(np.log(dxy).diff(21), dates, strict), 22)
    put("tnx", asof(tnx, dates, strict), 1)
    put("tnx_chg_21", asof(tnx.diff(21), dates, strict), 22)
    put("term_spread", asof(tnx - irx, dates, strict), 1)
    own = CLOSE[a]
    others = {"SPX": ["BRENT"], "BRENT": ["SPX"], "BTC": ["SPX", "BRENT"]}[a]
    for o in others:
        oc = CLOSE[o]
        tag = o.lower()
        put(f"{tag}_ret_5", asof(np.log(oc).diff(5), dates, strict), 6)
        put(f"{tag}_ret_21", asof(np.log(oc).diff(21), dates, strict), 22)
        # кореляція, бета, відношення волатильностей — на спільних датах обох рядів (календар іншого активу), далі as-of
        common = oc.index.intersection(own.index)
        r_o = np.log(oc.loc[common]).diff()
        r_a = np.log(own.loc[common]).diff()
        corr = r_a.rolling(63).corr(r_o)
        beta = r_a.rolling(63).cov(r_o) / r_o.rolling(63).var()
        vr = r_a.rolling(21).std() / r_o.rolling(21).std()
        # значення на спільній даті використовує і закриття іншого активу — те саме правило доступності
        put(f"corr63_{tag}", asof(corr, dates, strict), 64)
        if a != "SPX" and o == "SPX":
            put("beta63_spx", asof(beta, dates, strict), 64)
        put(f"volratio21_{tag}", asof(vr, dates, strict), 22)
    return pd.DataFrame(F), W


rows = []
for a in ASSETS:
    c = CLOSE[a]
    dates = c.index
    T, WT = technical(c)
    E, WE = exogenous(a, dates)
    ind = pd.read_parquet(U2 + f"indicators/{a}_indicators.parquet")
    ind["date"] = pd.to_datetime(ind["date"])
    C = ind.set_index("date")[C_ALL].reindex(dates)
    X = pd.concat([T, E.set_index(dates), C], axis=1)
    X.index.name = "date"
    X.reset_index().to_parquet(f"features/{a}_raw.parquet")
    for n in T:
        rows.append(dict(asset=a, feature=n, group="T", family="T", W=WT[n]))
    for n in E:
        rows.append(dict(asset=a, feature=n, group="E", family="E", W=WE[n]))
    for n in C_ALL:
        rows.append(dict(asset=a, feature=n, group="C", family=FAMILY[n], W=W_IND[a]))
    print(
        a,
        "T",
        T.shape[1],
        "E",
        E.shape[1],
        "C",
        C.shape[1],
        "| перші дати без пропусків:",
        T.dropna().index.min().date(),
        E.dropna().index.min().date(),
        C.dropna().index.min().date(),
    )
pd.DataFrame(rows).to_csv("features/feature_list.csv", index=False)
