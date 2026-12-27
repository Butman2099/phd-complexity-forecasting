"""Калібрування правила виділення і класифікації подій на каталогах попередніх праць автора (додаток Г, табл. Г.1–Г.3).

Крок А (виявлення подій): ε0 і z_k — за макро-F1 збігу множини кваліфікованих просідань (z ≥ z_k) з подіями попередніх
каталогів (30 подій BTC; 16 подій DJIA → S&P 500 у межах 1951–2021; 22 події WTI → Brent).
Крок Б (клас «крах»): z_c і T_c — за макро-каппою Коена між старими й новими класами збіжних подій.
Крок В (мінімальний інтервал L між головними подіями): чутливість кількості головних подій і їх збігу до L ∈ {W; 1,5W;
2W}. Вхід: data/series_*.csv, events/prev_catalogs.csv.
Вихід: events/calib_A_detection.csv, calib_B_class.csv, calib_C_L.csv, calib_choice_auto.json.
Запуск: python scripts/03_calibrate.py
"""

import importlib.util, itertools, json, numpy as np, pandas as pd
from pathlib import Path

R = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('ev', R / 'scripts' / '02_events.py')
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)
M = list(ev.W)
PV = {n: ev.prev_for(n) for n in M}
TOL = pd.Timedelta(3, unit='D')


def detect_stats(q, prev):
    """Збіг усіх кваліфікованих просідань зі старими подіями (без декластеризації)."""
    hit_old = np.array([((q.t0 <= e.end + TOL) & (q.t1 >= e.start - TOL)).any() for _, e in prev.iterrows()])
    s0, s1 = prev.start.min() - pd.Timedelta(30, unit='D'), prev.end.max() + pd.Timedelta(30, unit='D')
    qq = q[(q.t0 >= s0) & (q.t1 <= s1)]
    hit_new = np.array([((prev.start - TOL <= r.t1) & (prev.end + TOL >= r.t0)).any() for _, r in qq.iterrows()])
    rec = hit_old.mean()
    prec = hit_new.mean() if len(qq) else 0
    f1 = 2 * rec * prec / (rec + prec) if rec + prec else 0
    crash = prev.old_class.values == 'crash'
    return dict(recall=rec, precision=prec, f1=f1, n_new=len(qq), crash_recall=hit_old[crash].mean())


EPS = [1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0]
TMIN = [3, 5]
ZK = [2.0, 2.25, 2.5, 2.75, 3.0, 3.5]
DD = {(n, e, t): ev.drawdowns(n, e, t) for n in M for e in EPS for t in TMIN}
A = []
for e, tm, zk in itertools.product(EPS, TMIN, ZK):
    row = dict(eps0=e, tmin=tm, zk=zk)
    for n in M:
        q = DD[(n, e, tm)]
        q = q[q.z >= zk]
        for k, v in detect_stats(q, PV[n]).items():
            row[f'{n}_{k}'] = v
    row['F1_macro'] = np.mean([row[f'{n}_f1'] for n in M])
    row['recall_macro'] = np.mean([row[f'{n}_recall'] for n in M])
    row['crash_recall_macro'] = np.mean([row[f'{n}_crash_recall'] for n in M])
    row['J'] = (row['F1_macro'] + row['crash_recall_macro']) / 2
    A.append(row)
A = pd.DataFrame(A).sort_values(['J', 'F1_macro'], ascending=False)
A.to_csv(R / 'events' / 'calib_A_detection.csv', index=False)
best = A.iloc[0]
e0, zk0, tm0 = float(best.eps0), float(best.zk), int(best.tmin)
print(
    'Крок A, найкращі:\n',
    A[
        ['eps0', 'tmin', 'zk', 'J', 'F1_macro', 'recall_macro', 'crash_recall_macro']
        + [f'{n}_{k}' for n in M for k in ('recall', 'precision', 'n_new', 'crash_recall')]
    ]
    .head(15)
    .round(3)
    .to_string(),
)

# Крок B: z_c, T_c за каппою (на всіх кваліфікованих просіданнях із кроку A)
ZC = [2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0]
TC = [5, 10, 15, 20, 30, 45, 60]
B = []
for zc, tc in itertools.product(ZC, TC):
    if zc <= zk0:
        continue
    row = dict(zc=zc, Tc=tc)
    for n in M:
        q = ev.classify(DD[(n, e0, tm0)], zk0, zc, tc, ev.W[n])
        st, m = ev.match(q, PV[n])
        row[f'{n}_kappa'] = st['kappa']
        row[f'{n}_acc'] = st['cls_acc']
        row[f'{n}_crash_share'] = (q.cls == 'crash').mean()
    row['kappa_macro'] = np.nanmean([row[f'{n}_kappa'] for n in M])
    row['acc_macro'] = np.nanmean([row[f'{n}_acc'] for n in M])
    B.append(row)
B = pd.DataFrame(B).sort_values(['kappa_macro', 'acc_macro'], ascending=False)
B.to_csv(R / 'events' / 'calib_B_class.csv', index=False)
print('\nКрок B (ε0 = %.2f, T_min = %d, z_k = %.2f):\n' % (e0, tm0, zk0), B.head(12).round(3).to_string())
zc0, tc0 = float(B.iloc[0].zc), int(B.iloc[0].Tc)

# Крок C: чутливість до L
C = []
for lm in [1.0, 1.5, 2.0]:
    row = dict(Lmult=lm)
    for n in M:
        q = ev.classify(DD[(n, e0, tm0)], zk0, zc0, tc0, int(lm * ev.W[n]))
        st, m = ev.match(q, PV[n])
        row[f'{n}_mains'] = int(q.main.sum())
        row[f'{n}_recall_main'] = st['recall']
        row[f'{n}_crash_mains'] = int((q.main & (q.cls == 'crash')).sum())
    C.append(row)
C = pd.DataFrame(C)
C.to_csv(R / 'events' / 'calib_C_L.csv', index=False)
print('\nКрок C:\n', C.round(3).to_string())
json.dump(
    dict(eps0=e0, tmin=tm0, zk=zk0, zc=zc0, Tc=tc0, Lmult=1.0),
    open(R / 'events' / 'calib_choice_auto.json', 'w'),
    indent=1,
)
