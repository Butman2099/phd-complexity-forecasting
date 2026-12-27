"""Дані розділу 3: завантаження, перевірка якості і звірка з рядами розділу 2 (підрозділ 3.1).

OHLC S&P 500 (^GSPC, з 1990 р.) і BTC-USD (з 17.09.2014) — Yahoo Finance через бібліотеку ml4t-data; Brent — ціни
закриття розділу 2 (EIA, лише закриття); екзогенні ряди набору E — VIX, індекс долара, доходності облігацій США
10 років і 13 тижнів, ціни двох інших активів.
Вихід: data/raw_<symbol>.parquet, data/ohlc_{SPX,BTC,BRENT}.parquet, data/exo.parquet, data/quality_ch3.json.
Запуск: python scripts/10_data.py   (R2_ROOT — тека chapter2 з рядами розділу 2; типово ../chapter2)
"""

import json, numpy as np, pandas as pd, polars as pl, warnings, logging

warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)
import structlog

structlog.configure(wrapper_class=structlog.make_filtering_bound_logger(logging.CRITICAL))
from ml4t.data.providers import YahooFinanceProvider
from ml4t.data.validation.ohlcv import OHLCVValidator
from ml4t.data.anomaly.detectors import ReturnOutlierDetector
import os

U = os.path.join(
    os.environ.get(
        "R2_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "chapter2"))
    ),
    "data",
    "",
)  # ряди розділу 2
END = "2026-09-30"
P = YahooFinanceProvider()
SYMS = {
    "^GSPC": "1950-01-01",
    "BTC-USD": "2014-09-17",
    "^VIX": "1990-01-01",
    "DX-Y.NYB": "1971-01-01",
    "^TNX": "1962-01-01",
    "^IRX": "1960-01-01",
}
raw, Q = {}, {}
for s, st in SYMS.items():
    df = P.fetch_ohlcv(s, st, "2026-10-01")
    df = df.with_columns(pl.col("timestamp").dt.replace_time_zone(None).dt.date().alias("date")).filter(
        pl.col("date") <= pd.Timestamp(END).date()
    )
    raw[s] = df
    df.write_parquet(f"data/raw_{s.replace('^','').replace('-','_').replace('.','_')}.parquet")
    v = OHLCVValidator(check_price_staleness=True, max_return_threshold=0.5 if s != "BTC-USD" else 0.6).validate(
        df.drop("date")
    )
    issues = [
        dict(
            rule=getattr(i, "rule", getattr(i, "check", "")),
            sev=str(getattr(i, "severity", "")),
            msg=str(getattr(i, "message", i))[:200],
        )
        for i in getattr(v, "issues", [])
    ]
    try:
        an = ReturnOutlierDetector().detect(df.drop("date"), s)
        n_an = len(an)
    except Exception as e:
        n_an = f"ERR {e}"
    Q[s] = dict(
        rows=df.height,
        first=str(df["date"].min()),
        last=str(df["date"].max()),
        passed=bool(getattr(v, "passed", getattr(v, "is_valid", None))),
        n_issues=len(issues),
        issues=issues[:12],
        return_outliers=n_an,
        dup_dates=int(df.height - df["date"].n_unique()),
        nonpos_close=int((df["close"] <= 0).sum()),
    )
    print(s, Q[s]["rows"], Q[s]["first"], Q[s]["last"], "issues", len(issues), "outliers", n_an)


# --- звірка закриття з рядами розділу 2 (на них пораховано індикатори)
def ch2(a):
    """Ряд цін закриття розділу 2."""
    d = pd.read_csv(U + f"series_{a}.csv", parse_dates=["date"])
    return d.set_index("date")["close"]


cmp = {}
for a, s in [("SPX", "^GSPC"), ("BTC", "BTC-USD")]:
    y = raw[s].to_pandas().assign(date=lambda x: pd.to_datetime(x["date"])).set_index("date")["close"]
    c = ch2(a)
    j = pd.concat([c.rename("ch2"), y.rename("ml4t")], axis=1, join="inner")
    rd = (j.ml4t / j.ch2 - 1).abs()
    cmp[a] = dict(
        common=len(j),
        max_rel_diff=float(rd.max()),
        n_diff_gt_1e6=int((rd > 1e-6).sum()),
        only_ch2=int(len(c.index.difference(y.index))),
        only_ml4t=int(len(y.index.difference(c.index))),
    )
    print(a, cmp[a])
Q["compare_with_ch2"] = cmp
# --- OHLC для розділу 3: закриття — ряд розділу 2 (основа індикаторів), High/Low — Yahoo (ml4t-data)
for a, s in [("SPX", "^GSPC"), ("BTC", "BTC-USD")]:
    y = (
        raw[s]
        .to_pandas()
        .assign(date=lambda x: pd.to_datetime(x["date"]))
        .set_index("date")[["open", "high", "low", "close"]]
    )
    c = ch2(a)
    o = pd.DataFrame({"close": c}).join(y[["open", "high", "low"]], how="left")
    # High/Low узгоджуємо з закриттям розділу 2 (розбіжності — лише округлення)
    o["high"] = np.fmax(o["high"], o["close"])
    o["low"] = np.fmin(o["low"], o["close"])
    o.reset_index().to_parquet(f"data/ohlc_{a}.parquet")
b = ch2("BRENT")
pd.DataFrame({"close": b, "open": np.nan, "high": b, "low": b}).reset_index().to_parquet("data/ohlc_BRENT.parquet")
# --- екзогенні ряди: закриття, календар джерела (торгові дні США)
ex = {}
for s, nm in [("^VIX", "VIX"), ("DX-Y.NYB", "DXY"), ("^TNX", "TNX"), ("^IRX", "IRX")]:
    y = raw[s].to_pandas().assign(date=lambda x: pd.to_datetime(x["date"])).set_index("date")["close"]
    ex[nm] = y
E = pd.DataFrame(ex).sort_index()
E.reset_index().rename(columns={"index": "date"}).to_parquet("data/exo.parquet")
Q["exo_missing_share"] = {k: float(E[k].isna().mean()) for k in E}
json.dump(Q, open("data/quality_ch3.json", "w"), ensure_ascii=False, indent=1, default=str)
print("exo", E.shape, E.index.min(), E.index.max(), Q["exo_missing_share"])
