"""Стандартизовані зміни індикаторів перед кожною подією і реакція на неї (підрозділи 2.2–2.3, табл. 2.7 і 2.11).

Перед подією — Δ̃ (статистика (2.29), стандартизована за спокійними точками відліку ринку, (2.30)).
Реакція — Δ̃^R: статистика (2.36) Δ^R(τ) = Ī[τ; τ + 19] − Ī[τ − 20; τ − 1], стандартизована так само.
Для груп схожості G1–G9 (G1–G6 — ентропії й MF, G7–G9 — RQA і граф) — медіана значень членів з вирівняним знаком
(validation/ch22_simgroups.csv); однаково для подій і для спокійних точок. «Поза звичайними коливаннями» — значення
за межами 5-го і 95-го процентилів тієї самої величини для спокійних точок відліку ринку.
Вихід: validation/ch22_event_stats.csv, validation/ch22_event_stats_calm.csv.
Запуск: python scripts/71_event_stats.py
"""

import importlib.util, numpy as np, pandas as pd
from pathlib import Path

R = Path(__file__).resolve().parents[1]
V = R / 'validation'


def load(name, file):
    """Імпорт скрипта з теки scripts як модуля (назви файлів починаються з цифр)."""
    spec = importlib.util.spec_from_file_location(name, R / 'scripts' / file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


ind = load('ind', '30_indicators.py')
vl = load('vl', '20_validation_lib.py')
vr = load('vr', '40_validation_run.py')
H = 60
h = 20
NAMES = ind.ALL_NAMES
G = pd.read_csv(V / 'ch22_simgroups.csv')
SG = dict(zip(G.indicator, G.sign))
GROUPS = {k: sub.indicator.tolist() for k, sub in G.groupby('group') if not k.startswith('X')}


def react_series(x):
    """Статистика реакції Δ^R (формула (2.36)) з h = 20 для кожної точки відліку."""
    m = pd.Series(x).rolling(h, min_periods=int(0.8 * h)).mean().values
    out = np.full(len(x), np.nan)
    t = np.arange(h, len(x) - h + 1)
    out[t] = m[t + h - 1] - m[t - 1]
    return out


rows, crows = [], []
for a in vl.ASSETS:
    I, n = vr.series(a)
    calm = np.flatnonzero(vl.calm_mask(a, H, vr.A_, vr.M_, n))
    E = vr.M_[(vr.M_.asset == a) & vr.M_.eligible].sort_values('i0')
    taus = E.i0.values.astype(int)
    Zp, Zr = {}, {}
    for c in NAMES:
        d = vl.delta_series(I[c], H)
        Zp[c] = SG[c] * vl.robust_z(d, d[calm])
        r = react_series(np.asarray(I[c], float))
        Zr[c] = SG[c] * vl.robust_z(r, r[calm])
    units = {**{k: m for k, m in GROUPS.items()}, **{c: [c] for c in NAMES}}
    for u, mem in units.items():
        ep = np.nanmedian(np.stack([Zp[c][taus] for c in mem]), 0)
        er = np.nanmedian(np.stack([Zr[c][taus] for c in mem]), 0)
        cp = np.nanmedian(np.stack([Zp[c][calm] for c in mem]), 0)
        cr = np.nanmedian(np.stack([Zr[c][calm] for c in mem]), 0)
        sgn = 1 if u in GROUPS else SG[u]  # окремі показники — у природному знаку
        ep, er, cp, cr = sgn * ep, sgn * er, sgn * cp, sgn * cr
        q = dict(
            q5_pre=np.nanpercentile(cp, 5),
            q95_pre=np.nanpercentile(cp, 95),
            q5_react=np.nanpercentile(cr, 5),
            q95_react=np.nanpercentile(cr, 95),
        )
        crows.append(dict(asset=a, unit=u, n_calm=int(np.sum(~np.isnan(cp))), **q))
        for j, e in enumerate(E.event_id.values):
            rows.append(
                dict(
                    asset=a,
                    event_id=e,
                    cls=E.cls.values[j],
                    origin=E.origin.values[j],
                    bubble=bool(E.B.values[j]),
                    unit=u,
                    is_group=u in GROUPS,
                    pre=ep[j],
                    react=er[j],
                    out_pre=bool(ep[j] < q['q5_pre'] or ep[j] > q['q95_pre']),
                    out_react=bool(er[j] < q['q5_react'] or er[j] > q['q95_react']),
                )
            )
EVS = pd.DataFrame(rows)
EVS.to_csv(V / 'ch22_event_stats.csv', index=False)
pd.DataFrame(crows).to_csv(V / 'ch22_event_stats_calm.csv', index=False)
for part, gs in [('2.2 (G1–G6)', ['G1', 'G2', 'G3', 'G4', 'G5', 'G6']), ('2.3 (G7–G9)', ['G7', 'G8', 'G9'])]:
    g = EVS[EVS.unit.isin(gs)]
    print(part, 'частка поза смугою, %')
    print((100 * g.groupby('asset')[['out_pre', 'out_react']].mean()).round(1))
    print((100 * g.groupby(['asset', 'cls'])[['out_pre', 'out_react']].mean()).round(1))
    print((100 * g.groupby('cls')[['out_pre', 'out_react']].mean()).round(1))
    print('усього', (100 * g[['out_pre', 'out_react']].mean()).round(1).to_dict())
