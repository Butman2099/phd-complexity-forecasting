"""Перевірка в межах режиму вибухового зростання: правила висновку на синтетичній сім'ї з 20 корельованих індикаторів
(до звернення до справжніх індикаторів; підрозділ 2.3; протокол П4).

20 синтетичних індикаторів — ковзні середні (вікно W) корельованого білого шуму; кореляційна матриця — матриця рангових
кореляцій Δ̃ 20 показників підтверджувальної сім'ї на спокійних точках відліку (validation/ch22_corr_pooled.csv)
з урахуванням заявленого знака. Календарі справжні (ознака режиму, каталог, класи точок відліку).
Моделі: MA; MA+REG (усі індикатори додатково реагують на режим у заявленому напрямі: + 2·sd·G).
Ефект: лінійна зміна в 60 днях перед початком ядра кожної придатної головної події з позитивними точками відліку,
однакова для всіх 20 індикаторів у заявленому напрямі (зсув Δ ≈ δ·σ_Δ).
Правила: (1) зведений показник — середнє 20 стандартизованих рядів, однобічний тест циклічного зсуву;
(2) підрахунок — щонайменше k з 20 значущих після БХ (однобічні тести) щонайменше в трьох парадигмах, k = 1, 3, 5;
(3) зведені показники парадигм з поправкою Холма (4 тести).
Запуск: python scripts/92b_p4_sim_family.py NREP hf only_B(0|1) [ринки|ALL] [моделі через кому]
        → validation/p4/p4_sim_family_<...>.csv
"""

import importlib.util, sys, time, numpy as np, pandas as pd
from pathlib import Path

R = Path(__file__).resolve().parents[1]
_s = importlib.util.spec_from_file_location('p4', R / 'scripts' / '91_p4_lib.py')
p4 = importlib.util.module_from_spec(_s)
_s.loader.exec_module(p4)
NREP = int(sys.argv[1])
HF = int(sys.argv[2])
ONLY_B = bool(int(sys.argv[3]))
MK = sys.argv[4].split(',') if len(sys.argv) > 4 and sys.argv[4] != 'ALL' else list(p4.ASSETS)
MODELS = sys.argv[5].split(',') if len(sys.argv) > 5 else ['MA', 'MA+REG']
RS = 299
H = 60
MIN_NEG = 30
A_, M_ = p4.load_catalog()
F = {a: p4.load_regime(a) for a in MK}
nrow = {a: len(F[a]) for a in MK}
K = list(p4.CONF)
PAR = [p4.PARADIGM[c] for c in K]
UP = sorted(set(PAR))
Cm = pd.read_csv(R / 'validation' / 'ch22_corr_pooled.csv', index_col=0).loc[K, K].values * np.outer(
    list(p4.CONF.values()), list(p4.CONF.values())
)
w_, v_ = np.linalg.eigh((Cm + Cm.T) / 2)
Lc = v_ * np.sqrt(np.clip(w_, 1e-8, None))  # Lc·Lc' ≈ Cm


def gshare(a):
    """Частка днів режиму у вікні W, що закінчується днем t (для моделі MA+REG)."""
    c = np.concatenate([[0], np.cumsum(F[a].astype(float))])
    w = p4.W[a]
    t = np.arange(nrow[a])
    return (c[t + 1] - c[np.maximum(t + 1 - w, 0)]) / w


G = {a: gshare(a) for a in MK}
P, N, EV = {}, {}, {}
for a in MK:
    P[a], N[a], ev = p4.classes(a, F[a], A_, M_, HF, H, ONLY_B)
    EV[a] = M_.loc[np.unique(ev), 'i0'].values.astype(int)
markets = [a for a in MK if len(N[a]) >= MIN_NEG]
offs = p4.offsets(markets, RS, seed=7)
print('ринки:', markets, {a: (len(P[a]), len(N[a]), len(EV[a])) for a in markets}, flush=True)
rows = []
t0 = time.time()
OUTF = (
    R
    / 'validation'
    / 'p4'
    / f"p4_sim_family_hf{HF}_{'B' if ONLY_B else 'all'}_{'_'.join(markets)}_{'_'.join(m.replace('+', '') for m in MODELS)}.csv"
)
for model in MODELS:
    rng = np.random.default_rng(101 + HF + int(ONLY_B) + (1000 if model == 'MA+REG' else 0))
    for delta in [0.0, 0.25, 0.5, 0.75, 1.0]:
        cnt = dict(comp=0, k1=0, k3=0, k5=0, par1=0, par3=0)
        nsig = []
        aucs = []
        for rep in range(NREP):
            Ds = {a: [] for a in markets}
            for a in markets:
                n = nrow[a]
                w = p4.W[a]
                E = rng.standard_normal((n + w, 20)) @ Lc.T
                I = np.array(
                    pd.DataFrame(E).rolling(w).mean().values[w:]
                )  # n × 20, у «вирівняному» просторі (заявлений напрям = +)
                if model == 'MA+REG':
                    I = I + 2 * I.std(axis=0) * G[a][:, None]
                if delta > 0:
                    for j in range(20):
                        sd = np.nanstd(p4.delta_series(I[:, j], H)[N[a]])
                        for t in EV[a]:
                            I[t - H : t, j] += np.linspace(0, 1, H) * delta * sd * 1.5
                Ds[a] = [p4.delta_series(I[:, j], H) for j in range(20)]
            # (1) зведений показник
            Dc = {a: p4.composite(Ds[a], [1] * 20) for a in markets}
            obs, null = p4.shift_test(Dc, P, N, offs)
            aucs.append(obs)
            cnt['comp'] += p4.p_one_sided(obs, null, 1) < 0.05
            # (2) окремі показники, БХ у сім'ї з 20
            p = np.empty(20)
            for j in range(20):
                o, nl = p4.shift_test({a: Ds[a][j] for a in markets}, P, N, offs)
                p[j] = p4.p_one_sided(o, nl, 1)
            sig = p4.bh(p) < 0.05
            npar = len({PAR[j] for j in range(20) if sig[j]})
            nsig.append(int(sig.sum()))
            cnt['k1'] += sig.sum() >= 1
            cnt['k3'] += (sig.sum() >= 3) and (npar >= 3)
            cnt['k5'] += (sig.sum() >= 5) and (npar >= 3)
            # (3) зведені показники парадигм, Холм за 4 тестами
            pp = np.empty(4)
            for q, u in enumerate(UP):
                idx = [j for j in range(20) if PAR[j] == u]
                o, nl = p4.shift_test(
                    {a: p4.composite([Ds[a][j] for j in idx], [1] * len(idx)) for a in markets}, P, N, offs
                )
                pp[q] = p4.p_one_sided(o, nl, 1)
            hs = p4.holm(pp) < 0.05
            cnt['par1'] += hs.sum() >= 1
            cnt['par3'] += hs.sum() >= 3
        rows.append(
            dict(
                hf=HF,
                only_B=ONLY_B,
                markets='+'.join(markets),
                model=model,
                delta=delta,
                n_events=int(sum(len(EV[a]) for a in markets)),
                n_pos=int(sum(len(P[a]) for a in markets)),
                n_neg=int(sum(len(N[a]) for a in markets)),
                auc_comp_mean=float(np.mean(aucs)),
                mean_n_sig=float(np.mean(nsig)),
                **{f'reject_{q}': v / NREP for q, v in cnt.items()},
            )
        )
        print(
            {q: (round(float(v), 3) if isinstance(v, (float, np.floating)) else v) for q, v in rows[-1].items()},
            round(time.time() - t0),
            's',
            flush=True,
        )
        pd.DataFrame(rows).to_csv(OUTF, index=False)
