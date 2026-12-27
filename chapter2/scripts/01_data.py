"""Ряди цін закриття трьох ринків і перевірки їх якості (підрозділ 2.1, табл. 2.1).

S&P 500 — Yahoo Finance ^GSPC з 03.01.1950; BTC-USD — Coin Metrics до 16.09.2014 і Yahoo Finance з 17.09.2014;
Brent — EIA RBRTE у версії 16.09.2026 (data/brent_eia_rbrte.csv) і поточна версія для 10–30.09.2026.
Дата відсікання — 30.09.2026.
Вхід: data/raw_* (00_download.py), data/brent_eia_rbrte.csv.
Вихід: data/series_{SPX,BTC,BRENT}.csv (date, close, source), data/quality.json.
Запуск: python scripts/01_data.py
"""

import json, numpy as np, pandas as pd
from pathlib import Path

D = Path(__file__).resolve().parents[1] / 'data'
CUT = pd.Timestamp('2026-09-30')
UPL = D  # версія EIA RBRTE від 16.09.2026 (brent_eia_rbrte.csv) — див. data/README.md


def yahoo(path):
    x = pd.read_csv(path, skiprows=[1, 2], index_col=0, parse_dates=True)
    return x['Close'].astype(float).rename('close')


# --- S&P 500: Yahoo Finance ^GSPC, ціна закриття
spx = yahoo(D / 'raw_GSPC_yahoo.csv').loc['1950-01-03':CUT].to_frame()
spx['source'] = 'Yahoo Finance'

# --- BTC-USD: Coin Metrics (PriceUSD) до 16.09.2014 + Yahoo Finance з 17.09.2014
cm = pd.read_csv(D / 'raw_BTC_coinmetrics.csv', parse_dates=['date']).set_index('date')['close']
yb = yahoo(D / 'raw_BTC-USD_yahoo.csv')
SPLICE = pd.Timestamp('2014-09-17')
btc = pd.concat(
    [
        cm.loc[: SPLICE - pd.Timedelta(days=1)].to_frame().assign(source='Coin Metrics'),
        yb.loc[SPLICE:CUT].to_frame().assign(source='Yahoo Finance'),
    ]
)
# узгодженість двох джерел BTC на спільному відрізку
j = cm.index.intersection(yb.index)
rel = (cm[j] / yb[j] - 1).abs()
r_cm, r_y = np.log(cm[j]).diff(), np.log(yb[j]).diff()
ok = r_cm.notna() & r_y.notna()
btc_overlap = dict(
    n=int(len(j)),
    start=str(j.min().date()),
    end=str(j.max().date()),
    median_abs_rel_diff_pct=float(100 * rel.median()),
    p99_abs_rel_diff_pct=float(100 * rel.quantile(0.99)),
    corr_log_returns=float(np.corrcoef(r_cm[ok], r_y[ok])[0, 1]),
    rel_diff_at_splice_pct=float(100 * (cm[SPLICE] / yb[SPLICE] - 1)),
)

# --- Brent: EIA RBRTE. Версія від 16.09.2026 (повна) + поточна версія для 10–30.09.2026
old = pd.read_csv(UPL / 'brent_eia_rbrte.csv', parse_dates=['date']).set_index('date')['close']
new = pd.read_excel(D / 'raw_RBRTEd.xls', sheet_name='Data 1', skiprows=2)
new.columns = ['date', 'close']
new = new.dropna().assign(date=lambda d: pd.to_datetime(d.date)).set_index('date')['close'].astype(float)
common = old.index.intersection(new.index)
brent_vintage = dict(
    old_n=int(len(old)),
    new_n=int(len(new.loc[: old.index.max()])),
    common=int(len(common)),
    max_abs_diff_common=float((old[common] - new[common]).abs().max()),
    only_in_old=int(len(old.index.difference(new.index))),
    only_in_old_years=old.index.difference(new.index).year.value_counts().sort_index().to_dict(),
    only_in_new_before_cut=int(len(new.loc[: old.index.max()].index.difference(old.index))),
)
brent = pd.concat(
    [
        old.to_frame().assign(source='EIA (версія 16.09.2026)'),
        new.loc[old.index.max() + pd.Timedelta(days=1) : CUT].to_frame().assign(source='EIA (версія 13.10.2026)'),
    ]
)

W = {'SPX': 250, 'BTC': 100, 'BRENT': 250}
Q = {}
for name, s in [('SPX', spx), ('BTC', btc), ('BRENT', brent)]:
    s = s.sort_index()
    p = s['close']
    r = np.log(p).diff().dropna()
    gaps = pd.Series(p.index[1:] - p.index[:-1], index=p.index[1:]).dt.days
    lim = 1 if name == 'BTC' else 5
    big_gaps = gaps[gaps > lim]
    # серії нульових змін ціни (≥ 3 дні поспіль)
    z = (r == 0).astype(int)
    runs = z.groupby((z != z.shift()).cumsum()).agg(['first', 'size'])
    flat_runs = runs[(runs['first'] == 1) & (runs['size'] >= 3)]
    # робастна стандартизація доходностей ковзним MAD (вікно W)
    med = r.rolling(W[name], min_periods=50).median()
    mad = (r - med).abs().rolling(W[name], min_periods=50).median() * 1.4826
    rz = ((r - med) / mad).dropna()
    ext = rz[rz.abs() > 10]
    Q[name] = dict(
        n=int(len(p)),
        start=str(p.index.min().date()),
        end=str(p.index.max().date()),
        W=W[name],
        windows=int(len(p) - W[name] + 1),
        duplicates=int(p.index.duplicated().sum()),
        missing=int(p.isna().sum()),
        nonpositive=int((p <= 0).sum()),
        gaps_gt=lim,
        n_gaps=int(len(big_gaps)),
        max_gap_days=int(gaps.max()),
        gap_dates=[str(d.date()) for d in big_gaps.index[:20]],
        zero_ret_share=float((r == 0).mean()),
        flat_runs_ge3=int(len(flat_runs)),
        n_extreme_robust10=int(len(ext)),
        extreme=[(str(d.date()), round(float(r[d]) * 100, 2), round(float(rz[d]), 1)) for d in ext.index],
        min_ret_pct=float(100 * (np.exp(r.min()) - 1)),
        min_ret_date=str(r.idxmin().date()),
        max_ret_pct=float(100 * (np.exp(r.max()) - 1)),
        max_ret_date=str(r.idxmax().date()),
        sd_daily_logret=float(r.std()),
    )
    s.to_csv(D / f'series_{name}.csv', index_label='date')
Q['BTC']['overlap_coinmetrics_yahoo'] = btc_overlap
Q['BRENT']['eia_vintages'] = brent_vintage
json.dump(Q, open(D / 'quality.json', 'w'), ensure_ascii=False, indent=1, default=str)
for k, v in Q.items():
    print(k, {kk: vv for kk, vv in v.items() if kk not in ('extreme', 'gap_dates')})
    print('  extreme:', v['extreme'][:30])
