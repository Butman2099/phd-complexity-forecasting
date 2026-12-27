"""Каталог подій за відкаліброваними параметрами і тест вибухового зростання (BSADF) перед піком (підрозділ 2.1).

Вхід: data/series_*.csv, events/calib_choice.json, events/prev_catalogs.csv.
Вихід: events/catalog_all.csv (усі кваліфіковані просідання), events/catalog_main.csv (головні події),
events/prev_match.csv (зіставлення з каталогами попередніх праць, табл. Г.4–Г.5).
Запуск: python scripts/04_catalog.py
"""

import importlib.util, json, numpy as np, pandas as pd
from pathlib import Path

R = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('ev', R / 'scripts' / '02_events.py')
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)
spec2 = importlib.util.spec_from_file_location('bs', R / 'scripts' / 'bsadf.py')
bs = importlib.util.module_from_spec(spec2)
spec2.loader.exec_module(bs)
C = json.load(open(R / 'events' / 'calib_choice.json'))
NAME = {'SPX': 'S&P 500', 'BTC': 'BTC-USD', 'BRENT': 'Brent'}
BUB_M = {'SPX': 500, 'BTC': 200, 'BRENT': 500}  # довжина відрізка до піку для BSADF (2W)
K = 60  # кількість останніх кінцевих точок перед початком падіння (t0)

allq, mm = [], []
for n in ev.W:
    p = ev.load(n)
    x = np.log(p.values)
    q = ev.classify(ev.drawdowns(n, C['eps0'], C['tmin']), C['zk'], C['zc'], C['Tc'], int(C['Lmult'] * ev.W[n]))
    q.insert(0, 'asset', n)
    q['open_end'] = q.i_trough == len(p) - 1
    # BSADF перед початком ядра падіння t0 (лише дані до t0 включно); бульбашка — вибухове ЗРОСТАННЯ (дрейф > 0)
    S, cv, pv, dr = [], [], [], []
    for _, r in q.iterrows():
        i = int(r.i0)
        M = BUB_M[n]
        if i + 1 < M:
            S.append(np.nan)
            cv.append(np.nan)
            pv.append(np.nan)
            dr.append(np.nan)
            continue
        s_, c_, p_, d_ = bs.explosive_test(x[i + 1 - M : i + 1], K=K, B=499, seed=i)
        S.append(s_)
        cv.append(c_)
        pv.append(p_)
        dr.append(d_)
    q['bsadf'] = S
    q['bsadf_cv95'] = cv
    q['bsadf_p'] = pv
    q['bsadf_drift'] = dr
    q['bubble'] = (q.bsadf_p < 0.05) & (q.bsadf_drift > 0)
    # нарощення ціни за 250 (S&P, Brent) / 100 (BTC) днів до піку — довідково
    w = ev.W[n]
    q['runup_pct'] = [100 * (np.exp(x[int(i)] - x[max(int(i) - w, 0)]) - 1) for i in q.i_peak]
    st, m = ev.match(q, ev.prev_for(n))
    m.insert(0, 'asset', n)
    allq.append(q)
    mm.append(m)
    print(
        n,
        'кваліфікованих',
        len(q),
        'головних',
        int(q.main.sum()),
        'крахів серед головних',
        int((q.main & (q.cls == 'crash')).sum()),
        'бульбашок серед головних',
        int((q.main & q.bubble).sum()),
        {k: round(v, 3) if isinstance(v, float) else v for k, v in st.items()},
    )

A = pd.concat(allq, ignore_index=True)
A.to_csv(R / 'events' / 'catalog_all.csv', index=False)
Mn = A[A.main].copy().sort_values(['asset', 't0']).reset_index(drop=True)
Mn['event_id'] = [f"{a}-{k + 1:02d}" for a, g in Mn.groupby('asset', sort=False) for k in range(len(g))]
Mn.to_csv(R / 'events' / 'catalog_main.csv', index=False)
pd.concat(mm).to_csv(R / 'events' / 'prev_match.csv', index=False)
pd.set_option('display.width', 250)
pd.set_option('display.max_rows', 300)
print(
    Mn[
        [
            'event_id',
            'peak',
            't0',
            't1',
            'T',
            'drop_pct',
            'z',
            'm3',
            'cls',
            'bsadf',
            'bsadf_cv95',
            'bsadf_p',
            'bsadf_drift',
            'bubble',
            'runup_pct',
        ]
    ]
    .round(2)
    .to_string()
)
