"""Перевірка в межах режиму вибухового зростання: тест на синтетичних індикаторах, виконаний до звернення до справжніх
індикаторів (підрозділ 2.3; протокол П4).

Справжні календарі: ознака режиму F, каталог подій, класи точок відліку. Синтетичний індикатор не пов'язаний із
завершенням режиму:
  MA      — ковзне середнє білого шуму з вікном W;
  MA+RW   — те саме плюс повільне випадкове блукання рівня;
  MA+REG  — те саме плюс зсув рівня, пропорційний частці днів режиму у вікні W (індикатор реагує на сам режим,
            але не на його завершення): I = MA + 2·sd(MA)·G.
Потужність: лінійна зміна в 60 днях перед початком ядра кожної придатної головної події (зсув Δ ≈ δ·σ_Δ), δ = 0,5 і 1,0.
Тести: циклічний зсув, однобічний у заявленому напрямі (+) і двобічний; для MA+REG — також залишок після вилучення
лінійного впливу ΔG (контрольний ряд — та сама частка режиму з власним шумом).
Запуск: python scripts/92_p4_sim.py [NREP] [ринки через кому] → validation/p4/p4_sim[_<ринки>].csv
"""

import importlib.util, sys, time, numpy as np, pandas as pd
from pathlib import Path

R = Path(__file__).resolve().parents[1]
_s = importlib.util.spec_from_file_location('p4', R / 'scripts' / '91_p4_lib.py')
p4 = importlib.util.module_from_spec(_s)
_s.loader.exec_module(p4)
NREP = int(sys.argv[1]) if len(sys.argv) > 1 else 200
MK = sys.argv[2].split(',') if len(sys.argv) > 2 else list(p4.ASSETS)
RS = 499
H = 60
A_, M_ = p4.load_catalog()
F = {a: p4.load_regime(a) for a in MK}
nrow = {a: len(F[a]) for a in MK}


def gshare(a):
    """Частка днів режиму у вікні W, що закінчується днем t (для моделі MA+REG)."""
    c = np.concatenate([[0], np.cumsum(F[a].astype(float))])
    w = p4.W[a]
    t = np.arange(nrow[a])
    return (c[t + 1] - c[np.maximum(t + 1 - w, 0)]) / w


G = {a: gshare(a) for a in MK}
rows = []
for hf, only_B in [(20, False), (20, True), (60, False), (60, True)]:
    P, N, EV = {}, {}, {}
    for a in MK:
        P[a], N[a], ev = p4.classes(a, F[a], A_, M_, hf, H, only_B)
        EV[a] = M_.loc[np.unique(ev), 'i0'].values.astype(int)
    markets = [a for a in MK if len(N[a]) >= 30]
    offs = p4.offsets(markets, RS, seed=7)
    rng = np.random.default_rng(11 + hf + int(only_B))
    t0 = time.time()
    for model in ['MA', 'MA+RW', 'MA+REG']:
        for delta in ([0.0, 0.5, 1.0] if model != 'MA+RW' else [0.0]):
            rej = dict(one=0, two=0, one_res=0, two_res=0)
            aucs = []
            for k in range(NREP):
                D, C = {}, {}
                for a in markets:
                    n = nrow[a]
                    w = p4.W[a]
                    I = np.array(pd.Series(rng.standard_normal(n + w)).rolling(w).mean().values[w:])
                    sdI = np.std(I)
                    if model == 'MA+RW':
                        I = I + np.cumsum(rng.standard_normal(n)) * (0.2 / np.sqrt(w))
                    if model == 'MA+REG':
                        I = I + 2 * sdI * G[a]
                    if delta > 0:
                        sd = np.nanstd(p4.delta_series(I, H)[N[a]])
                        for t in EV[a]:
                            I[t - H : t] += np.linspace(0, 1, H) * delta * sd * 1.5
                    D[a] = p4.delta_series(I, H)
                    Bv = G[a] + pd.Series(rng.standard_normal(n + w)).rolling(w).mean().values[w:]
                    C[a] = p4.delta_series(Bv, H)[:, None]
                obs, null = p4.shift_test(D, P, N, offs)
                aucs.append(obs)
                rej['one'] += p4.p_one_sided(obs, null, 1) < 0.05
                rej['two'] += p4.p_two_sided(obs, null) < 0.05
                if model == 'MA+REG':
                    o2, n2 = p4.shift_test(D, P, N, offs, C)
                    rej['one_res'] += p4.p_one_sided(o2, n2, 1) < 0.05
                    rej['two_res'] += p4.p_two_sided(o2, n2) < 0.05
            rows.append(
                dict(
                    hf=hf,
                    only_B=only_B,
                    model=model,
                    delta=delta,
                    markets='+'.join(markets),
                    n_events=int(sum(len(EV[a]) for a in markets)),
                    n_pos=int(sum(len(P[a]) for a in markets)),
                    n_neg=int(sum(len(N[a]) for a in markets)),
                    auc_mean=float(np.mean(aucs)),
                    **{
                        f'reject_{q}': (v / NREP if (model == 'MA+REG' or 'res' not in q) else np.nan)
                        for q, v in rej.items()
                    },
                )
            )
            print(
                {q: (round(float(v), 3) if isinstance(v, (float, np.floating)) else v) for q, v in rows[-1].items()},
                round(time.time() - t0),
                's',
                flush=True,
            )
            pd.DataFrame(rows).to_csv(
                R / 'validation' / 'p4' / ('p4_sim.csv' if len(MK) == 3 else f"p4_sim_{'_'.join(MK)}.csv"), index=False
            )
