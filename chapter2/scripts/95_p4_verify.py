"""Перевірка в межах режиму вибухового зростання: незалежна звірка розрахунку.

python scripts/95_p4_verify.py classes   — властивості класів точок відліку (лише ціни, ознака режиму, каталог)
python scripts/95_p4_verify.py results   — після основного розрахунку: зведений показник і тест циклічного зсуву
                                            перераховуються окремим прямим кодом (np.roll усього ряду, без функцій
                                            91_p4_lib, крім завантаження даних) і порівнюються з
                                            validation/p4/p4_composite.csv і p4_results.csv
"""

import importlib.util, sys, json, numpy as np, pandas as pd
from pathlib import Path

R = Path(__file__).resolve().parents[1]
_s = importlib.util.spec_from_file_location('p4', R / 'scripts' / '91_p4_lib.py')
p4 = importlib.util.module_from_spec(_s)
_s.loader.exec_module(p4)
V = R / 'validation' / 'p4'
CFG = json.loads((R / 'scripts' / '91_p4_config.json').read_text())
A_, M_ = p4.load_catalog()
HF = CFG['hf_main']
H = 60


def classes():
    """Перевірка властивостей класів точок відліку."""
    for a in p4.ASSETS:
        F = p4.load_regime(a)
        n = len(F)
        w = p4.W[a]
        d = pd.read_csv(R / 'data' / f'series_{a}.csv').date.values
        P, N, ev = p4.classes(a, F, A_, M_, HF, H, False)
        assert all(F[t - 1] == 1 for t in P) and all(F[t - 1] == 1 for t in N), 'якір поза режимом'
        assert len(set(P) & set(N)) == 0
        E = M_[(M_.asset == a) & M_.eligible]
        i0s = E.i0.values.astype(int)
        for t in P:
            assert ((i0s >= t) & (i0s <= t + HF - 1)).any(), 'позитивний якір без події в горизонті'
        q0 = A_[A_.asset == a].i0.values.astype(int)
        q1 = A_[A_.asset == a].i1.values.astype(int)
        m1 = M_[M_.asset == a].i1.values.astype(int)
        for t in N:
            assert not ((q0 >= t) & (q0 <= t + HF - 1)).any(), 'негативний якір перед кваліфікованим ядром'
            assert not ((q0 <= t) & (t <= q1)).any(), 'негативний якір усередині ядра'
            assert not ((m1 <= t) & (t < m1 + w)).any(), 'негативний якір у W днів після головної події'
            assert w + H <= t <= n - HF
        # усі якорі режиму, що не увійшли до жодного класу, мають причину вилучення
        reg = np.flatnonzero(np.concatenate([[0], F[:-1]]) == 1)
        rest = sorted(set(reg) - set(P) - set(N))
        why = dict(before_core=0, in_core=0, after_main=0, edge=0)
        for t in rest:
            if t < w + H or t > n - HF:
                why['edge'] += 1
            elif ((q0 <= t) & (t <= q1)).any():
                why['in_core'] += 1
            elif ((q0 >= t) & (q0 <= t + HF - 1)).any():
                why['before_core'] += 1
            elif ((m1 <= t) & (t < m1 + w)).any():
                why['after_main'] += 1
            else:
                raise AssertionError(f'якір режиму {t} без класу і без причини')
        print(
            a, 'якорів режиму', len(reg), '= позитивних', len(P), '+ негативних', len(N), '+ вилучених', len(rest), why
        )
        for e in np.unique(ev):
            ts = P[ev == e]
            print(
                '   ',
                M_.loc[e, 'event_id'],
                't0',
                str(M_.loc[e, 't0'])[:10],
                'B' if M_.loc[e, 'B'] else '-',
                M_.loc[e, 'origin'],
                '| позитивні якорі:',
                d[ts.min()],
                '…',
                d[ts.max()],
                f'({len(ts)})',
            )
    print('властивості класів виконано')


def results():
    """Незалежний перерахунок зведеного показника і тесту циклічного зсуву та порівняння з результатами."""
    comp = pd.read_csv(V / 'p4_composite.csv')
    res = pd.read_csv(V / 'p4_results.csv')
    mk = comp[(comp.variant == 'main')].markets.iloc[0].split('+')
    P, N, D, Dind = {}, {}, {}, {}
    names = list(p4.CONF)
    for a in mk:
        F = p4.load_regime(a)
        P[a], N[a], _ = p4.classes(a, F, A_, M_, HF, H, CFG['only_B_main'])
        I, n = p4.load_indicators(a, names)
        Z = []
        Dind[a] = {}
        for c in names:
            x = pd.Series(I[c])
            h = H // 3
            m = x.rolling(h, min_periods=int(np.ceil(0.8 * h))).mean().values
            d = np.full(n, np.nan)
            d[H:] = m[H - 1 : n - 1] - m[h - 1 : n - H + h - 1]  # Δ_H(τ) = Ī[τ−h; τ−1] − Ī[τ−H; τ−H+h−1]
            Dind[a][c] = d
            v = d[~np.isnan(d)]
            med = np.median(v)
            mad = 1.4826 * np.median(np.abs(v - med))
            Z.append(p4.CONF[c] * (d - med) / mad)
        Z = np.vstack(Z)
        ok = np.mean(~np.isnan(Z), axis=0) >= 0.8
        z = np.full(Z.shape[1], np.nan)
        z[ok] = np.nanmean(Z[:, ok], axis=0)
        D[a] = z

    def stat(series, shift):
        pos, neg = [], []
        for a in mk:
            x = np.roll(series[a], -shift[a])
            vn = x[N[a]]
            vp = x[P[a]]
            ref = vn[~np.isnan(vn)]
            med = np.median(ref)
            mad = 1.4826 * np.median(np.abs(ref - med))
            pos.append((vp - med) / mad)
            neg.append((vn - med) / mad)
        pos = np.concatenate(pos)
        neg = np.concatenate(neg)
        pos = pos[~np.isnan(pos)]
        neg = neg[~np.isnan(neg)]
        return (np.sum(pos[:, None] > neg[None, :]) + 0.5 * np.sum(pos[:, None] == neg[None, :])) / (
            len(pos) * len(neg)
        )

    offs = p4.offsets(mk, CFG['R_main'], seed=p4.SEED + 2)  # ті самі зсуви, що в composite_tests('main', seed=2)
    obs = stat(D, {a: 0 for a in mk})
    null = np.array([stat(D, {a: int(offs[a][k]) for a in mk}) for k in range(CFG['R_main'])])
    p = (1 + np.sum(null >= obs - 1e-12)) / (len(null) + 1)
    c0 = comp[(comp.variant == 'main') & (comp.composite == 'усі 20')].iloc[0]
    print(
        f'зведений показник: AUC {obs:.6f} (файл {c0.auc:.6f}), p {p:.4f} (файл {c0.p_one:.4f}); різниця AUC {abs(obs - c0.auc):.2e}, p {abs(p - c0.p_one):.2e}'
    )
    mx = 0.0
    for c in names:
        o = stat({a: Dind[a][c] for a in mk}, {a: 0 for a in mk})
        mx = max(mx, abs(o - res[(res.variant == 'main') & (res.indicator == c)].auc.iloc[0]))
    print(f'окремі 20 показників: найбільша різниця AUC {mx:.2e}')


if __name__ == '__main__':
    {'classes': classes, 'results': results}[sys.argv[1]]()
