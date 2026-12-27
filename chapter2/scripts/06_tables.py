"""Дані таблиць 2.1 (емпірична база) і 2.2 (каталог головних подій) та деталізація збігу з каталогами попередніх праць
(додаток Г, табл. Г.4–Г.5).

Вхід: data/series_*.csv, data/quality.json, events/*. Вихід: events/table_2_1.csv, table_2_2.csv,
prev_match_detail.csv, prev_match_summary.csv.
Запуск: python scripts/06_tables.py
"""

import json, numpy as np, pandas as pd
from pathlib import Path

R = Path(__file__).resolve().parents[1]
Q = json.load(open(R / 'data' / 'quality.json'))
C = json.load(open(R / 'events' / 'calib_choice.json'))
W = {'SPX': 250, 'BTC': 100, 'BRENT': 250}
NAME = {'SPX': 'S&P 500', 'BTC': 'BTC-USD', 'BRENT': 'Brent'}
f = lambda v, d=1: f'{v:.{d}f}'.replace('.', ',')
dmy = lambda s: pd.Timestamp(s).strftime('%d.%m.%Y')

# ---------- Табл. 2.1
rows = []
src = {
    'SPX': 'Yahoo Finance [36], ^GSPC, ціна закриття',
    'BTC': 'Coin Metrics (до 16.09.2014) + Yahoo Finance [36] (з 17.09.2014)',
    'BRENT': 'U.S. EIA [35], RBRTE (Europe Brent Spot Price FOB)',
}
cal = {'SPX': 'торгові дні NYSE', 'BTC': 'календарні дні', 'BRENT': 'торгові дні'}
for n in ['SPX', 'BTC', 'BRENT']:
    q = Q[n]
    checks = [
        f"дублікатів {q['duplicates']}, пропусків {q['missing']}, непозитивних цін {q['nonpositive']}",
        f"розривів > {q['gaps_gt']} дн.: {q['n_gaps']} (найбільший {q['max_gap_days']} дн.)",
        f"нульових змін ціни {f(100 * q['zero_ret_share'], 2)} %",
        f"екстремальних доходностей (|робастна z| > 10): {q['n_extreme_robust10']}",
    ]
    if n == 'BTC':
        o = q['overlap_coinmetrics_yahoo']
        checks.append(
            f"розбіжність джерел 2014–2026 рр.: медіана {f(o['median_abs_rel_diff_pct'], 2)} %, кореляція доходностей {f(o['corr_log_returns'], 3)}; ряд 2011–2014 рр. звірено з Bitstamp (кореляція доходностей 0,938)"
        )
    if n == 'BRENT':
        v = q['eia_vintages']
        checks.append(
            f"поточна версія EIA (13.10.2026) не містить {v['only_in_old']} спостережень 1987–2014 рр. з версії 16.09.2026; на спільних датах значення збігаються"
        )
    rows.append(
        {
            'Актив': NAME[n],
            'Джерело': src[n],
            'Період': f"{dmy(q['start'])}–{dmy(q['end'])}",
            'Календар': cal[n],
            'Спостережень': q['n'],
            'W, днів': q['W'],
            'Вікон': q['windows'],
            'σ денних лог-доходностей, %': f(100 * q['sd_daily_logret'], 2),
            'Мін. / макс. денна доходність, %': f"{f(q['min_ret_pct'])} ({dmy(q['min_ret_date'])}) / {f(q['max_ret_pct'])} ({dmy(q['max_ret_date'])})",
            'Перевірки якості': '; '.join(checks),
        }
    )
T1 = pd.DataFrame(rows)
T1.to_csv(R / 'events' / 'table_2_1.csv', index=False)

# ---------- Табл. 2.2
m = pd.read_csv(R / 'events' / 'catalog_main_final.csv', parse_dates=['peak', 'trough', 't0', 't1', 'trigger_date'])
pm = pd.read_csv(R / 'events' / 'prev_match.csv')
prev = pd.read_csv(R / 'events' / 'prev_catalogs.csv', parse_dates=['start', 'end'])
ORI = {'endogenous': 'ендогенна', 'exogenous': 'екзогенна', 'mixed': 'змішана', 'undetermined': 'невизначена'}
CLS = {'crash': 'крах', 'critical': 'критична'}
PREVN = {'SPX': 'DJIA', 'BTC': 'BTC', 'BRENT': 'WTI'}
rows = []
for r in m.itertuples():
    pv = prev[
        (prev.market == PREVN[r.asset])
        & (prev.start <= r.t1 + pd.Timedelta(3, unit='D'))
        & (prev.end >= r.t0 - pd.Timedelta(3, unit='D'))
    ]
    old = ', '.join(f"№ {int(e.no)} ({'крах' if e.old_class == 'crash' else 'крит.'})" for e in pv.itertuples()) or '—'
    trig = f"{r.trigger_date.strftime('%d.%m.%Y')}: {r.description_uk}" if r.decision == 'yes' else '—'
    rows.append(
        {
            'Код': r.event_id,
            'Пік': r.peak.strftime('%d.%m.%Y'),
            'Ядро падіння': f"{r.t0.strftime('%d.%m.%Y')}–{r.t1.strftime('%d.%m.%Y')}",
            'T, дн.': int(r.T),
            'Падіння, %': f(r.drop_pct),
            'z': f(r.z, 2),
            'min r/σ': f(r.m3, 1),
            'Клас': CLS[r.cls],
            'BSADF, p': '—' if pd.isna(r.p) else f(r.p, 3),
            'Тригер': trig,
            'source_key': r.source_key if r.decision == 'yes' else '',
            'Походження': ORI[r.origin],
            'Попередній каталог': old,
        }
    )
T2 = pd.DataFrame(rows)
T2.to_csv(R / 'events' / 'table_2_2.csv', index=False)


# ---------- Деталізація незбігів: максимальний z усередині інтервалу старої події (ядро ≥ min(3, довжина))
def zmax_interval(n, a, b):
    """Найбільша нормована інтенсивність z на відрізку [a; b] ряду n (для події попереднього каталогу)."""
    s = pd.read_csv(R / 'data' / f'series_{n}.csv', parse_dates=['date']).set_index('date').close
    x = np.log(s.values)
    r = np.diff(x, prepend=np.nan)
    sig = pd.Series(r).rolling(W[n], min_periods=W[n]).std().values
    idx = s.index
    i0 = idx.searchsorted(a - pd.Timedelta(3, unit='D'))
    i1 = idx.searchsorted(b + pd.Timedelta(3, unit='D'), side='right') - 1
    if i1 <= i0 or np.isnan(sig[i0]):
        return np.nan, np.nan
    best, drop = -np.inf, np.nan
    for i in range(i0, i1):
        for j in range(i + min(3, i1 - i0), i1 + 1):
            z = (x[i] - x[j]) / (sig[i] * np.sqrt(j - i))
            if z > best:
                best, drop = z, 100 * (1 - np.exp(x[j] - x[i]))
    return best, drop


out = []
for mk, n in [('BTC', 'BTC'), ('DJIA', 'SPX'), ('WTI', 'BRENT')]:
    s = pd.read_csv(R / 'data' / f'series_{n}.csv', parse_dates=['date']).date
    first_ok = s.iloc[W[n]]
    for e in prev[prev.market == mk].itertuples():
        mm = pm[(pm.asset == n) & (pm.no == e.no)]
        if e.start < first_ok:
            reason = 'поза періодом даних (немає повного вікна W)'
            matched = main = False
            zm = np.nan
            drop = np.nan
            ncls = ''
        else:
            r0 = mm.iloc[0]
            matched = bool(r0.matched)
            main = bool(r0.matched_main)
            ncls = r0.get('new_cls', '') if matched else ''
            zm, drop = zmax_interval(n, e.start, e.end)
            if matched and main:
                reason = 'відтворено як головну подію'
            elif matched:
                reason = 'відтворено як супутню подію (у межах L від сильнішої)'
            elif np.isnan(zm):
                reason = 'немає даних'
            elif zm >= C['zk']:
                reason = f'максимальне z на інтервалі = {f(zm, 2)}, але інтервал входить до довшого ε-просідання з інтенсивнішим ядром поза ним'
            else:
                reason = f'максимальне z на інтервалі = {f(zm, 2)} < z_k'
        out.append(
            dict(
                catalog=mk,
                no=e.no,
                start=e.start.date(),
                end=e.end.date(),
                old_pct=e.pct,
                old_class=e.old_class,
                matched=matched,
                matched_main=main,
                new_cls=ncls,
                z_max_interval=zm,
                drop_max_core_pct=drop,
                reason=reason,
            )
        )
D = pd.DataFrame(out)
D.to_csv(R / 'events' / 'prev_match_detail.csv', index=False)
summ = (
    D[D.reason != 'поза періодом даних (немає повного вікна W)']
    .groupby('catalog')
    .agg(
        n=('no', 'size'),
        reproduced=('matched', 'mean'),
        as_main=('matched_main', 'mean'),
        crash_n=('old_class', lambda s: (s == 'crash').sum()),
    )
)
crash_rec = (
    D[(D.old_class == 'crash') & (D.reason != 'поза періодом даних (немає повного вікна W)')]
    .groupby('catalog')
    .matched.mean()
)
summ['crash_reproduced'] = crash_rec
print(summ.round(3))
summ.to_csv(R / 'events' / 'prev_match_summary.csv')
pd.set_option('display.width', 220)
pd.set_option('display.max_rows', 100)
print(
    D[~D.matched][['catalog', 'no', 'start', 'end', 'old_pct', 'old_class', 'z_max_interval', 'reason']]
    .round(2)
    .to_string()
)
print(T1.T.to_string())
