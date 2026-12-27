"""Перевірка в межах режиму вибухового зростання: розмір первинного тесту (зведений показник 20 корельованих
синтетичних індикаторів) за правильної нульової гіпотези (підрозділ 2.3; протокол П4).

Більше повторень, ніж у 92b_p4_sim_family.py (там 200), для точнішої оцінки частки хибних відхилень.
Моделі: MA, MA+RW (повільне блукання рівня кожного індикатора), MA+REG. Основний варіант: h_f = 20, усі придатні події.
Запуск: python scripts/92c_p4_sim_size.py [NREP] → validation/p4/p4_sim_size.csv
"""

import importlib.util, sys, time, numpy as np, pandas as pd
from pathlib import Path

R = Path(__file__).resolve().parents[1]
_s = importlib.util.spec_from_file_location('p4', R / 'scripts' / '91_p4_lib.py')
p4 = importlib.util.module_from_spec(_s)
_s.loader.exec_module(p4)
NREP = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
RS = 499
H = 60
HF = 20
MIN_NEG = 30
A_, M_ = p4.load_catalog()
MK = list(p4.ASSETS)
F = {a: p4.load_regime(a) for a in MK}
nrow = {a: len(F[a]) for a in MK}
K = list(p4.CONF)
Cm = pd.read_csv(R / 'validation' / 'ch22_corr_pooled.csv', index_col=0).loc[K, K].values * np.outer(
    list(p4.CONF.values()), list(p4.CONF.values())
)
w_, v_ = np.linalg.eigh((Cm + Cm.T) / 2)
Lc = v_ * np.sqrt(np.clip(w_, 1e-8, None))
G = {}
for a in MK:
    c = np.concatenate([[0], np.cumsum(F[a].astype(float))])
    w = p4.W[a]
    t = np.arange(nrow[a])
    G[a] = (c[t + 1] - c[np.maximum(t + 1 - w, 0)]) / w
P, N = {}, {}
for a in MK:
    P[a], N[a], _ = p4.classes(a, F[a], A_, M_, HF, H, False)
markets = [a for a in MK if len(N[a]) >= MIN_NEG]
offs = p4.offsets(markets, RS, seed=7)
rows = []
t0 = time.time()
for model in ['MA', 'MA+RW', 'MA+REG']:
    rng = np.random.default_rng(301 + len(model))
    rej = dict(a05=0, a10=0, a01=0)
    aucs = []
    for rep in range(NREP):
        Dc = {}
        for a in markets:
            n = nrow[a]
            w = p4.W[a]
            I = np.array(pd.DataFrame(rng.standard_normal((n + w, 20)) @ Lc.T).rolling(w).mean().values[w:])
            if model == 'MA+RW':
                I = I + np.cumsum(rng.standard_normal((n, 20)), axis=0) * (0.2 / np.sqrt(w))
            if model == 'MA+REG':
                I = I + 2 * I.std(axis=0) * G[a][:, None]
            Dc[a] = p4.composite([p4.delta_series(I[:, j], H) for j in range(20)], [1] * 20)
        obs, null = p4.shift_test(Dc, P, N, offs)
        p = p4.p_one_sided(obs, null, 1)
        aucs.append(obs)
        rej['a05'] += p < 0.05
        rej['a10'] += p < 0.10
        rej['a01'] += p < 0.01
    rows.append(
        dict(
            model=model,
            markets='+'.join(markets),
            nrep=NREP,
            auc_mean=float(np.mean(aucs)),
            auc_sd=float(np.std(aucs)),
            reject_05=rej['a05'] / NREP,
            reject_10=rej['a10'] / NREP,
            reject_01=rej['a01'] / NREP,
        )
    )
    print(rows[-1], round(time.time() - t0), 's', flush=True)
    pd.DataFrame(rows).to_csv(R / 'validation' / 'p4' / 'p4_sim_size.csv', index=False)
