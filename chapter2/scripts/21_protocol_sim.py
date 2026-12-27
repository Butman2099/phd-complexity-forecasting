"""Перевірка тестів протоколу на синтетичних індикаторах, виконана до розрахунку справжніх індикаторів (підрозділ 2.1;
протокол валідації, табл. П.1).

Нульові моделі індикатора (не пов'язані з календарем подій):
  MA      — ковзне середнє білого шуму з вікном W (автокореляція, як у віконних індикаторах);
  MA+RW   — те саме плюс повільне випадкове блукання рівня;
  MA+JUMP — те саме плюс стрибок рівня на W днів після кожної кваліфікованої події (крах входить у вікно і виходить з
            нього); через кластеризацію криз такий індикатор пов'язаний з майбутніми подіями лише через минулу
            турбулентність.
Контрольний ряд волатильності B_t — той самий стрибок плюс власний шум; тест «понад волатильність» — AUC залишку Δ_I
                                    після
регресії на Δ_B (оцінка на спокійних точках відліку), значущість — циклічний зсув (стовпець таблиці протоколу).
Тести: (1) циклічний зсув (основний), (2) бутстреп-ДІ AUC (події — з поверненням, спокійні точки — стаціонарний бутстреп
із середнім блоком W + H), (3) плацебо з псевдоподіями серед спокійних точок (відхилено), (4) тест Манна–Уїтні.
Потужність: лінійний спад у 60 днях перед кожною подією, зсув Δ ≈ δ·σ_Δ.
Вхід: data/series_*.csv, events/catalog_*.csv. Вихід: validation/protocol_sim.csv.
Запуск: python scripts/21_protocol_sim.py [NREP]
"""

import importlib.util, time, sys, numpy as np, pandas as pd
from pathlib import Path
from scipy.stats import mannwhitneyu

R = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('vl', R / 'scripts' / '20_validation_lib.py')
vl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(vl)
(R / 'validation').mkdir(exist_ok=True)
H = 60
NREP = int(sys.argv[1]) if len(sys.argv) > 1 else 200
RP = 999
BB = 300
A, M = vl.load_catalog()
rng = np.random.default_rng(1)
rows = []
for a in vl.ASSETS:
    n = vl.n_rows(a)
    w = vl.W[a]
    ev = M[(M.asset == a) & M.eligible].i0.values.astype(int)
    q0 = A[A.asset == a].i0.values.astype(int)
    calm = np.flatnonzero(vl.calm_mask(a, H, A, M, n))
    sets = vl.pseudo_sets(calm, len(ev), R_rep=RP, seed=7)
    offs = vl.shift_offsets(n, RP, min_shift=w + H, seed=7)
    t0 = time.time()
    for model in ['MA', 'MA+RW', 'MA+JUMP']:
        for delta in ([0.0, 0.5, 1.0] if model != 'MA+RW' else [0.0]):
            rej = dict(shift=0, shift_resid=0, boot=0, pseudo=0, mw=0)
            aucs = []
            for k in range(NREP):
                e = rng.standard_normal(n + w)
                I = pd.Series(e).rolling(w).mean().values[w:]
                sdI = np.std(I[w:])
                if model == 'MA+RW':
                    I = I + np.cumsum(rng.standard_normal(n)) * (0.2 / np.sqrt(w))
                jump = np.zeros(n)
                if model == 'MA+JUMP':
                    for t in q0:
                        jump[t : t + w] += 2 * sdI
                    I = I + jump
                Bv = jump + pd.Series(rng.standard_normal(n + w)).rolling(w).mean().values[w:]
                if delta > 0:
                    d0 = vl.delta_series(I, H)
                    sd = np.nanstd(d0[calm])
                    for t in ev:
                        I[t - H : t] -= np.linspace(0, 1, H) * delta * sd * 1.5
                d = vl.delta_series(I, H)
                obs = vl.auc(d[ev], d[calm])
                aucs.append(obs)
                rej['shift'] += vl.two_sided_p(obs, vl.shift_null(d, {'g': ev}, calm, offs)['g']) < 0.05
                res = vl.residualize(d, [vl.delta_series(Bv, H)], calm)
                rej['shift_resid'] += (
                    vl.two_sided_p(vl.auc(res[ev], res[calm]), vl.shift_null(res, {'g': ev}, calm, offs)['g']) < 0.05
                )
                rej['pseudo'] += vl.two_sided_p(obs, vl.placebo_auc_null(d, calm, sets)) < 0.05
                rej['mw'] += mannwhitneyu(d[ev], d[calm], alternative='two-sided').pvalue < 0.05
                lo, hi = vl.auc_ci(d[ev], d[calm], B=BB, mean_block=w + H, seed=k)
                rej['boot'] += not (lo <= 0.5 <= hi)
            rows.append(
                dict(
                    asset=a,
                    model=model,
                    delta=delta,
                    n_events=len(ev),
                    n_calm=len(calm),
                    auc_mean=np.mean(aucs),
                    **{f'reject_{k}': v / NREP for k, v in rej.items()},
                )
            )
            print(
                {k: (round(v, 3) if isinstance(v, float) else v) for k, v in rows[-1].items()},
                round(time.time() - t0),
                's',
                flush=True,
            )
S = pd.DataFrame(rows)
S.to_csv(R / 'validation' / 'protocol_sim.csv', index=False)
