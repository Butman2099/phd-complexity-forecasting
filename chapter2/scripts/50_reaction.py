"""Реакція індикаторів на саму подію — описовий аналіз поза зафіксованим протоколом (підрозділи 2.2–2.3, рис. 2.20).

Статистика реакції (формула (2.36)):
    Δ^R(τ) = Ī[τ; τ + h − 1] − Ī[τ − h; τ − 1],  h = 20,
тобто середнє значення індикатора за перші h днів від початку ядра падіння мінус середнє за h днів перед ним.
Ковзні вікна, що закінчуються в [τ; τ + h − 1], містять дні падіння, тому Δ^R вимірює реакцію індикатора на подію,
а не передвісник. Точки відліку ті самі, що в протоколі (події — початок ядра t0; спокійні точки — з H = 60, отже
в [τ; τ + H] кваліфікованих ядер немає). Значущість — циклічний зсув (R = 1 999, як у перевірках S1–S9);
поправка БХ у сім'ї з 78 індикаторів ринку для кожної групи.
Вихід: validation/reaction_main_<A>.csv, reaction_pooled.csv, reaction_main.csv (з поправками).
Запуск: python scripts/50_reaction.py asset <SPX|BTC|BRENT> | pooled | final
"""

import importlib.util, sys, os, time, numpy as np, pandas as pd
from pathlib import Path

R = Path(__file__).resolve().parents[1]


def load(name, file):
    """Імпорт скрипта з теки scripts як модуля (назви файлів починаються з цифр)."""
    spec = importlib.util.spec_from_file_location(name, R / 'scripts' / file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


ind = load('ind', '30_indicators.py')
vl = load('vl', '20_validation_lib.py')
vr = load('vr', '40_validation_run.py')
V = R / 'validation'
H = 60
h = 20
R_SHIFT = int(os.environ.get('R_SHIFT', 1999))
NAMES, CTRL = ind.ALL_NAMES, ind.CTRL_NAMES


def reaction_series(I, h=h, min_frac=0.8):
    """Статистика реакції Δ^R(τ) = Ī[τ; τ + h − 1] − Ī[τ − h; τ − 1] (формула (2.36)) для кожної τ."""
    I = pd.Series(np.asarray(I, float))
    n = len(I)
    m = I.rolling(h, min_periods=int(np.ceil(min_frac * h))).mean().values  # m[t] — середнє за [t − h + 1; t]
    out = np.full(n, np.nan)
    tau = np.arange(h, n - h + 1)
    out[tau] = m[tau + h - 1] - m[tau - 1]
    return out


def asset_run(a):
    """Реакція індикаторів для одного ринку: AUC і тест циклічного зсуву за групами подій."""
    t0 = time.time()
    I, n = vr.series(a)
    w = vl.W[a]
    calm = np.flatnonzero(vl.calm_mask(a, H, vr.A_, vr.M_, n))
    E = vr.M_[(vr.M_.asset == a) & vr.M_.eligible].sort_values('i0')
    G = {k: v.i0.values.astype(int) for k, v in vr.groups_of(E).items()}
    offs = vl.shift_offsets(n, R_SHIFT, min_shift=w + H, seed=vl.SEED + 50)
    D = {c: reaction_series(I[c]) for c in NAMES + CTRL}
    rows = []
    for c in NAMES + CTRL:
        d = D[c]
        nul = vl.shift_null(d, G, calm, offs)
        dz = vl.robust_z(d, d[calm])
        for g, ev in G.items():
            au = vl.auc(d[ev], d[calm])
            row = dict(
                asset=a,
                indicator=c,
                paradigm=vr.PARADIGM[c],
                group=g,
                n_e=int(np.sum(~np.isnan(d[ev]))),
                auc=au,
                p_shift=vl.two_sided_p(au, nul[g]),
                med_dtilde=float(np.nanmedian(dz[ev])),
            )
            rows.append(row)
    pd.DataFrame(rows).to_csv(V / f'reaction_main_{a}.csv', index=False)
    print(a, 'готово', round(time.time() - t0), 's', flush=True)


def pooled_run():
    """Реакція індикаторів в об'єднаній вибірці трьох ринків."""
    t0 = time.time()
    S = {a: vr.series(a) for a in vl.ASSETS}
    calm, EV, offs = {}, {}, {}
    for a in vl.ASSETS:
        I, n = S[a]
        calm[a] = np.flatnonzero(vl.calm_mask(a, H, vr.A_, vr.M_, n))
        EV[a] = vr.M_[(vr.M_.asset == a) & vr.M_.eligible]
        o = vl.shift_offsets(n, R_SHIFT, min_shift=vl.W[a] + H, seed=vl.SEED + 51)
        if len(o) < R_SHIFT:
            o = np.concatenate([o, np.random.default_rng(vl.SEED + 52).choice(o, R_SHIFT - len(o))])
        offs[a] = o
    allE = pd.concat(EV.values())
    G = vr.groups_of(allE, pooled=True)
    gidx = {g: {a: v[v.asset == a].i0.values.astype(int) for a in vl.ASSETS} for g, v in G.items()}
    rows = []
    for c in NAMES + CTRL:
        Z = {}
        for a in vl.ASSETS:
            I, n = S[a]
            d = reaction_series(I[c])
            Z[a] = vl.robust_z(d, d[calm[a]])
        null = {g: np.empty(R_SHIFT) for g in G}
        for k in range(R_SHIFT):
            cs = np.concatenate([Z[a][(calm[a] + offs[a][k]) % len(Z[a])] for a in vl.ASSETS])
            cs = np.sort(cs[~np.isnan(cs)])
            for g in G:
                p = np.concatenate([Z[a][(gidx[g][a] + offs[a][k]) % len(Z[a])] for a in vl.ASSETS])
                p = p[~np.isnan(p)]
                lo = np.searchsorted(cs, p, 'left')
                hi = np.searchsorted(cs, p, 'right')
                null[g][k] = np.mean((lo + 0.5 * (hi - lo)) / len(cs))
        for g in G:
            pos = np.concatenate([Z[a][gidx[g][a]] for a in vl.ASSETS])
            neg = np.concatenate([Z[a][calm[a]] for a in vl.ASSETS])
            au = vl.auc(pos, neg)
            rows.append(
                dict(
                    indicator=c,
                    paradigm=vr.PARADIGM[c],
                    group=g,
                    level='raw',
                    n_e=int(np.sum(~np.isnan(pos))),
                    auc=au,
                    p_shift=vl.two_sided_p(au, null[g]),
                    med_dtilde=float(np.nanmedian(pos)),
                )
            )
    df = pd.DataFrame(rows)
    df['p_bh'] = np.nan
    for (g, lab), idx in df[df.indicator.isin(NAMES)].groupby(['group', 'level']).groups.items():
        df.loc[idx, 'p_bh'] = vl.bh(df.loc[idx, 'p_shift'].values)
    df.to_csv(V / 'reaction_pooled.csv', index=False)
    print('pooled готово', round(time.time() - t0), 's', flush=True)


def final_run():
    """Поправка БХ у сім'ї з 78 індикаторів ринку для кожної групи (validation/reaction_main.csv)."""
    m = pd.concat([pd.read_csv(V / f'reaction_main_{a}.csv') for a in vl.ASSETS], ignore_index=True)
    m['p_bh'] = np.nan
    for (a, g), idx in m[m.indicator.isin(NAMES)].groupby(['asset', 'group']).groups.items():
        m.loc[idx, 'p_bh'] = vl.bh(m.loc[idx, 'p_shift'].values)
    m.to_csv(V / 'reaction_main.csv', index=False)
    s = m[m.indicator.isin(NAMES)]
    print(
        s.groupby(['asset', 'group'])
        .apply(lambda x: pd.Series(dict(A=int((x.p_bh < 0.05).sum()), A_nom=int((x.p_shift < 0.05).sum()))))
        .to_string()
    )
    for c in CTRL:
        print(
            m[(m.indicator == c) & (m.group == 'all')][['asset', 'indicator', 'auc', 'p_shift']].to_string(header=False)
        )


if __name__ == '__main__':
    mode = sys.argv[1]
    if mode == 'asset':
        asset_run(sys.argv[2])
    elif mode == 'pooled':
        pooled_run()
    elif mode == 'final':
        final_run()
