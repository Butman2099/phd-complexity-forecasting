"""Походження подій і остаточний каталог головних подій (підрозділ 2.1, табл. 2.2, табл. Г.6).

Походження:
  B (бульбашка) — BSADF: вибухове зростання (p < 0,05 за диким бутстрепом, дрейф > 0) серед 60 останніх кінцевих точок
      до найвищої ціни за W днів перед початком ядра t0 (лише дані до цього піку; 04b_bubble.py);
  X (тригер) — датований зовнішній шок у межах [дата(i0 − 5); t1], який сучасні джерела прямо пов'язують з падінням
      (рішення 'yes' у events/triggers.csv);
  ендогенна: B і не X; екзогенна: X і не B; змішана: B і X; невизначена: ні B, ні X.
Придатність для перевірки передвісників: i0 ≥ W + 60 (повне вікно індикатора і 60-денне передкризове вікно).
Вхід: events/catalog_main.csv, events/bubble_majorpeak.csv, events/triggers.csv.
Вихід: events/catalog_main_final.csv.
Запуск: python scripts/05_finalize.py
"""

import json, numpy as np, pandas as pd
from pathlib import Path

R = Path(__file__).resolve().parents[1]
W = {'SPX': 250, 'BTC': 100, 'BRENT': 250}
H = 60
m = pd.read_csv(R / 'events' / 'catalog_main.csv', parse_dates=['peak', 'trough', 't0', 't1'])
b = pd.read_csv(R / 'events' / 'bubble_majorpeak.csv')
t = pd.read_csv(R / 'events' / 'triggers.csv', parse_dates=['trigger_date'])
m = m.merge(b[['event_id', 'major_peak', 'S', 'cv', 'p', 'drift', 'bubble2']], on='event_id', how='left')
m = m.merge(t, on='event_id', how='left')
win_ok = []
for r in m.itertuples():
    s = pd.read_csv(R / 'data' / f'series_{r.asset}.csv', parse_dates=['date']).date
    lo = s.iloc[max(int(r.i0) - 5, 0)]
    win_ok.append(bool(pd.notna(r.trigger_date) and lo <= r.trigger_date <= r.t1))
m['trigger_in_window'] = win_ok
bad = m[(m.decision == 'yes') & ~m.trigger_in_window]
assert bad.empty, f'тригери поза вікном: {bad.event_id.tolist()}'
m['B'] = m.bubble2.fillna(False).astype(bool)
m['X'] = (m.decision == 'yes') & m.trigger_in_window
m['origin'] = np.select([m.B & ~m.X, m.X & ~m.B, m.B & m.X], ['endogenous', 'exogenous', 'mixed'], 'undetermined')
m.loc[m.S.isna() & ~m.X, 'origin'] = 'undetermined'
m['eligible'] = [int(r.i0) >= W[r.asset] + H for r in m.itertuples()]
m.to_csv(R / 'events' / 'catalog_main_final.csv', index=False)
pd.set_option('display.width', 220)
pd.set_option('display.max_rows', 200)
print(pd.crosstab([m.asset, m.cls], m.origin, margins=True))
print(m.groupby('asset').eligible.agg(['sum', 'count']))
print(m[['event_id', 't0', 't1', 'drop_pct', 'z', 'cls', 'B', 'X', 'origin', 'eligible']].to_string())
