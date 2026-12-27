"""Спільний вибір параметрів правила (кроки А і Б калібрування, додаток Г).

Серед конфігурацій кроку А з J ≥ max(J) − 0,01 обирається та, що дає найбільшу макро-каппу класу «крах» (крок Б).
Вхід: data/series_*.csv, events/prev_catalogs.csv. Вихід: events/calib_joint.csv, events/calib_choice.json.
Запуск: python scripts/03b_joint.py
"""

import importlib.util, itertools, json, numpy as np, pandas as pd
from pathlib import Path

R = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('ev', R / 'scripts' / '02_events.py')
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)
M = list(ev.W)
PV = {n: ev.prev_for(n) for n in M}
A = pd.read_csv(R / 'events' / 'calib_A_detection.csv')
cand = A[A.J >= A.J.max() - 0.01]
ZC = [3.5, 4.0, 4.5, 5.0, 5.5, 6.0]
TC = [5, 10, 15, 20, 30, 45, 60]
rows = []
for _, c in cand.iterrows():
    DD = {n: ev.drawdowns(n, c.eps0, int(c.tmin)) for n in M}
    for zc, tc in itertools.product(ZC, TC):
        if zc <= c.zk:
            continue
        r = dict(eps0=c.eps0, tmin=int(c.tmin), zk=c.zk, J=c.J, zc=zc, Tc=tc)
        for n in M:
            q = ev.classify(DD[n], c.zk, zc, tc, ev.W[n])
            st, m = ev.match(q, PV[n])
            r[f'{n}_kappa'] = st['kappa']
            r[f'{n}_acc'] = st['cls_acc']
            r[f'{n}_mains'] = int(q.main.sum())
            r[f'{n}_crash_mains'] = int((q.main & (q.cls == 'crash')).sum())
        r['kappa_macro'] = np.nanmean([r[f'{n}_kappa'] for n in M])
        r['acc_macro'] = np.nanmean([r[f'{n}_acc'] for n in M])
        rows.append(r)
J = pd.DataFrame(rows).sort_values(['kappa_macro', 'J', 'acc_macro'], ascending=False)
J.to_csv(R / 'events' / 'calib_joint.csv', index=False)
pd.set_option('display.width', 250)
print(J.head(15).round(3).to_string())
b = J.iloc[0]
json.dump(
    dict(eps0=float(b.eps0), tmin=int(b.tmin), zk=float(b.zk), zc=float(b.zc), Tc=int(b.Tc), Lmult=1.0),
    open(R / 'events' / 'calib_choice.json', 'w'),
    indent=1,
)

# Правило вибору: крок A — максимум J (поверхня J пласка: 0,70–0,71 у широкій області, див. calib_A_detection.csv);
# крок B для обраних (ε0, T_min, z_k) — максимум κ, за рівності — менші z_c і T_c (більше подій класу «крах» за тієї
# самої узгодженості).
a = A.sort_values('J', ascending=False).iloc[0]
Jb = J[(J.eps0 == a.eps0) & (J.tmin == a.tmin) & (J.zk == a.zk)]
Jb = Jb[Jb.kappa_macro >= Jb.kappa_macro.max() - 1e-9].sort_values(['zc', 'Tc'])
b = Jb.iloc[0]
json.dump(
    dict(
        eps0=float(a.eps0),
        tmin=int(a.tmin),
        zk=float(a.zk),
        zc=float(b.zc),
        Tc=int(b.Tc),
        Lmult=1.0,
        J=float(a.J),
        kappa_macro=float(b.kappa_macro),
        rule='A: argmax J; B: argmax kappa, ties -> min zc, min Tc',
    ),
    open(R / 'events' / 'calib_choice.json', 'w'),
    indent=1,
)
print('\nОбрано:', open(R / 'events' / 'calib_choice.json').read())
