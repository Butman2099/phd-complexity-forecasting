"""Ознака бульбашки B для головних подій (підрозділ 2.1, формула (2.5)).

Тест BSADF (bsadf.py) на лог-цінах вікна M = 2W, що закінчується найвищою ціною t* за W днів до початку ядра t0
(включно); статистика — максимум за K = 60 останніх кінцевих точок до цього піку; використовуються лише дані до піку.
Вхід: data/series_*.csv, events/catalog_main.csv. Вихід: events/bubble_majorpeak.csv.
Запуск: python scripts/04b_bubble.py
"""

import importlib.util, numpy as np, pandas as pd
from pathlib import Path

R = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('bs', R / 'scripts' / 'bsadf.py')
bs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bs)
W = {'SPX': 250, 'BTC': 100, 'BRENT': 250}
K = 60
m = pd.read_csv(R / 'events' / 'catalog_main.csv')
out = []
for r in m.itertuples():
    p = pd.read_csv(R / 'data' / f'series_{r.asset}.csv', parse_dates=['date']).set_index('date').close
    x = np.log(p.values)
    i0 = int(r.i0)
    w = W[r.asset]
    ipk = max(i0 - w + 1, 0) + int(np.argmax(x[max(i0 - w + 1, 0) : i0 + 1]))
    M = 2 * w
    if ipk + 1 < M:
        out.append(
            dict(
                event_id=r.event_id,
                major_peak=p.index[ipk].date(),
                lag_days=i0 - ipk,
                S=np.nan,
                cv=np.nan,
                p=np.nan,
                drift=np.nan,
            )
        )
        continue
    S, cv, pv, d = bs.explosive_test(x[ipk + 1 - M : ipk + 1], K=K, B=499, seed=ipk)
    out.append(dict(event_id=r.event_id, major_peak=p.index[ipk].date(), lag_days=i0 - ipk, S=S, cv=cv, p=pv, drift=d))
o = pd.DataFrame(out)
o['bubble2'] = (o.p < 0.05) & (o.drift > 0)
o.to_csv(R / 'events' / 'bubble_majorpeak.csv', index=False)
pd.set_option('display.width', 200)
pd.set_option('display.max_rows', 200)
print(o.round(3).to_string())
print(o.groupby(o.event_id.str.split('-').str[0]).bubble2.sum())
