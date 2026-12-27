"""Перевірка індикаторів-передвісників за зафіксованим протоколом (підрозділи 2.1–2.3, табл. 2.8, 2.12, 2.13,
табл. Г.7, Г.9; протокол validation/Протокол_валідації_передвісників.md).

Для кожного ринку: AUC зміни індикатора перед подіями (формули (2.29)–(2.30)) з тестом циклічного зсуву (2.31) і
95 % бутстреп-ДІ; гіпотеза H4 — AUC залишку після вилучення лінійного впливу зміни Δα; сигнальне правило і час
випередження поза вибіркою (2.33)–(2.34). Об'єднана вибірка трьох ринків — групи подій за класом і походженням.
Поправки БХ і Холма (2.32), гіпотези H3 і H4.
Вихід: validation/results_main*.csv, results_leadtime*.csv, results_h4*.csv, results_pooled.csv, summary.json.
Запуск: python scripts/40_validation_run.py asset <SPX|BTC|BRENT>
        python scripts/40_validation_run.py pooled
        python scripts/40_validation_run.py final
Змінні середовища R_SHIFT і B_BOOT зменшують кількість зсувів і бутстреп-вибірок для пробного прогону.
"""

import importlib.util, sys, json, time, numpy as np, pandas as pd
from pathlib import Path
from scipy.stats import spearmanr

R = Path(__file__).resolve().parents[1]


def load(name, file):
    """Імпорт скрипта з теки scripts як модуля (назви файлів починаються з цифр)."""
    spec = importlib.util.spec_from_file_location(name, R / 'scripts' / file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


ind = load('ind', '30_indicators.py')
vl = load('vl', '20_validation_lib.py')
V = R / 'validation'
import os

H = 60
R_SHIFT = int(os.environ.get("R_SHIFT", 9999))
B_BOOT = int(os.environ.get("B_BOOT", 2000))
MIN_GROUP = 8
NAMES = ind.ALL_NAMES
CTRL = ind.CTRL_NAMES
PARADIGM = {
    **{n: 'ентропії' for n in ind.ENT_NAMES},
    **{n: 'MF-DFA' for n in ind.MF_NAMES},
    **{n: 'RQA' for n in ind.RQA_NAMES},
    **{n: 'граф видимості' for n in ind.NVG_NAMES},
    **{n: 'контрольний' for n in CTRL},
}
A_, M_ = vl.load_catalog()


def series(a):
    """Ряди індикаторів і контрольних величин активу на всіх рядках ряду цін (NaN до першого повного вікна)."""
    df = pd.read_parquet(R / 'indicators' / f'{a}_indicators.parquet')
    n = vl.n_rows(a)
    out = {}
    for c in NAMES + CTRL + ['MFlin_' + x for x in ind.MF_NAMES]:
        x = np.full(n, np.nan)
        x[df.t.values] = df[c].values
        out[c] = x
    return out, n


def groups_of(E, pooled=False):
    """Групи подій (усі, крахи, критичні, екзогенні, ендогенні), у яких щонайменше MIN_GROUP подій."""
    g = {
        'all': E,
        'crash': E[E.cls == 'crash'],
        'critical': E[E.cls == 'critical'],
        'exo': E[E.origin == 'exogenous'],
        'endo': E[E.origin == 'endogenous'],
    }
    return {k: v for k, v in g.items() if len(v) >= MIN_GROUP}


def asset_run(a):
    """Перевірка для одного ринку: AUC, тест циклічного зсуву, ДІ, H4, сигнальне правило і час випередження."""
    t0 = time.time()
    I, n = series(a)
    w = vl.W[a]
    calm = np.flatnonzero(vl.calm_mask(a, H, A_, M_, n))
    E = M_[(M_.asset == a) & M_.eligible].sort_values('i0')
    G = {k: v.i0.values.astype(int) for k, v in groups_of(E).items()}
    offs = vl.shift_offsets(n, R_SHIFT, min_shift=w + H, seed=vl.SEED)
    D = {c: vl.delta_series(I[c], H) for c in I}
    # навчальна / тестова частини для часу випередження
    ev_all = G['all']
    k_tr = int(np.ceil(len(ev_all) / 2))
    split = ev_all[k_tr - 1]
    rows, h4, lt = [], [], []
    for c in NAMES + CTRL:
        d = D[c]
        miss_e = int(np.isnan(d[ev_all]).sum())
        miss_c = float(np.isnan(d[calm]).mean())
        informative = (miss_e / len(ev_all) <= 0.2) and (miss_c <= 0.2)
        dz = vl.robust_z(d, d[calm])
        nul = vl.shift_null(d, G, calm, offs)
        for g, ev in G.items():
            au = vl.auc(d[ev], d[calm])
            lo, hi = vl.auc_ci(d[ev], d[calm], B=B_BOOT, mean_block=w + H, seed=vl.SEED)
            row = dict(
                asset=a,
                indicator=c,
                paradigm=PARADIGM[c],
                group=g,
                n_e=int(np.sum(~np.isnan(d[ev]))),
                n_c=int(np.sum(~np.isnan(d[calm]))),
                informative=informative,
                auc=au,
                ci_lo=lo,
                ci_hi=hi,
                p_shift=vl.two_sided_p(au, nul[g]),
                med_dtilde=float(np.nanmedian(dz[ev])),
                share_neg=float(np.nanmean(dz[ev] < 0)),
            )
            rows.append(row)
        # H4: понад Δα (ентропії і MF, крім Δα)
        if c in ind.ENT_NAMES or (c in ind.MF_NAMES and c != 'dAlpha'):
            r4 = vl.residualize(d, [D['dAlpha']], calm)
            n4 = vl.shift_null(r4, {'all': ev_all}, calm, offs)['all']
            a4 = vl.auc(r4[ev_all], r4[calm])
            ok = ~np.isnan(d[calm]) & ~np.isnan(D['dAlpha'][calm])
            h4.append(
                dict(
                    asset=a,
                    indicator=c,
                    auc_beyond_dalpha=a4,
                    p_shift=vl.two_sided_p(a4, n4),
                    spearman_with_dalpha=spearmanr(d[calm][ok], D['dAlpha'][calm][ok])[0],
                )
            )
        # час випередження: стандартизація лише за навчальними спокійними якорями
        tr_c = calm[calm <= split]
        z_tr = vl.robust_z(d, d[tr_c])
        sgn = vl.auc(d[ev_all[:k_tr]], d[tr_c]) - 0.5
        r_ = vl.lead_time_eval(z_tr, ev_all, calm, split, H, sgn)
        lt.append(
            dict(
                asset=a,
                indicator=c,
                paradigm=PARADIGM[c],
                split_date=str(pd.read_csv(R / 'data' / f'series_{a}.csv').date.iloc[split]),
                **r_,
            )
        )
        print(a, c, round(time.time() - t0), 's', flush=True)
    pd.DataFrame(rows).to_csv(V / f'results_main_{a}.csv', index=False)
    pd.DataFrame(h4).to_csv(V / f'results_h4_{a}.csv', index=False)
    pd.DataFrame(lt).to_csv(V / f'results_leadtime_{a}.csv', index=False)


def pooled_run():
    """Об'єднана вибірка трьох ринків: Δ̃, стандартизована за спокійними точками кожного ринку, групи подій."""
    t0 = time.time()
    S = {a: series(a) for a in vl.ASSETS}
    calm, EV, offs = {}, {}, {}
    for a in vl.ASSETS:
        I, n = S[a]
        calm[a] = np.flatnonzero(vl.calm_mask(a, H, A_, M_, n))
        EV[a] = M_[(M_.asset == a) & M_.eligible]
        o = vl.shift_offsets(n, R_SHIFT, min_shift=vl.W[a] + H, seed=vl.SEED + 1)
        if (
            len(o)
            < R_SHIFT
            # BTC: лише n − 2(W + H) + 1 = 5 600 різних зсувів — доповнюємо повторним вибором (комбінації трьох ринків
            # лишаються різними)
        ):
            o = np.concatenate([o, np.random.default_rng(vl.SEED + 2).choice(o, R_SHIFT - len(o))])
        offs[a] = o
    allE = pd.concat(EV.values())
    G = groups_of(allE, pooled=True)
    rows = []
    gidx = {g: {a: v[v.asset == a].i0.values.astype(int) for a in vl.ASSETS} for g, v in G.items()}
    for c in NAMES + CTRL:
        Z = {}
        for a in vl.ASSETS:
            I, n = S[a]
            d = vl.delta_series(I[c], H)
            Z[a] = vl.robust_z(d, d[calm[a]])
        # нуль для всіх груп одночасно: ряди ринків зсуваються незалежно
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
                    paradigm=PARADIGM[c],
                    group=g,
                    level='raw',
                    n_e=int(np.sum(~np.isnan(pos))),
                    auc=au,
                    p_shift=vl.two_sided_p(au, null[g]),
                )
            )
        print('pooled', c, round(time.time() - t0), 's', flush=True)
    pd.DataFrame(rows).to_csv(V / 'results_pooled.csv', index=False)


def final_run():
    """Поправки БХ і Холма, підсумок гіпотез H3 і H4 (validation/summary.json)."""
    main = pd.concat([pd.read_csv(V / f'results_main_{a}.csv') for a in vl.ASSETS], ignore_index=True)
    mm = main[main.indicator.isin(NAMES)].copy()
    # поправки: сім'я = 78 індикаторів ринку × група
    mm['p_bh'] = np.nan
    for (a, g), idx in mm.groupby(['asset', 'group']).groups.items():
        sub = mm.loc[idx]
        ok = sub.informative.values
        adj = np.full(len(sub), np.nan)
        adj[ok] = vl.bh(sub['p_shift'].values[ok])
        mm.loc[idx, 'p_bh'] = adj
    al = mm.group == 'all'
    mm.loc[al, 'p_bh234'] = vl.bh(mm.loc[al, 'p_shift'].values)
    mm.loc[al, 'p_holm234'] = vl.holm(mm.loc[al, 'p_shift'].values)
    mm['level_A'] = mm.p_bh < 0.05
    mm['direction'] = np.where(mm.auc < 0.5, 'зниження', 'зростання')
    mm.to_csv(V / 'results_main.csv', index=False)
    # H4
    h4 = pd.concat([pd.read_csv(V / f'results_h4_{a}.csv') for a in vl.ASSETS], ignore_index=True)
    h4['p_bh'] = np.nan
    for a, idx in h4.groupby('asset').groups.items():
        h4.loc[idx, 'p_bh'] = vl.bh(h4.loc[idx, 'p_shift'].values)
    h4.to_csv(V / 'results_h4.csv', index=False)
    # об'єднана вибірка
    P = pd.read_csv(V / 'results_pooled.csv')
    P['p_bh'] = np.nan
    for (g, l), idx in P[P.indicator.isin(NAMES)].groupby(['group', 'level']).groups.items():
        P.loc[idx, 'p_bh'] = vl.bh(P.loc[idx, 'p_shift'].values)
    P.to_csv(V / 'results_pooled.csv', index=False)
    LT = pd.concat([pd.read_csv(V / f'results_leadtime_{a}.csv') for a in vl.ASSETS], ignore_index=True)
    LT.to_csv(V / 'results_leadtime.csv', index=False)
    # гіпотези
    A0 = mm[mm.group == 'all']

    def h3(level, dircol):
        out = {}
        for c, g in A0.groupby('indicator'):
            sig = g[g[level]]
            if len(sig) == 0:
                continue
            dirs = sig[dircol].unique()
            k = len(sig)
            cls = (
                ('універсальний' if k == 3 else 'частково універсальний' if k == 2 else 'специфічний')
                if len(dirs) == 1
                else 'різний напрям'
            )
            out[c] = dict(n_markets=k, markets=sig.asset.tolist(), direction=list(dirs), cls=cls)
        return out

    summ = dict(
        H3_level_A=h3('level_A', 'direction'),
        H4_beyond_dalpha={a: h4[(h4.asset == a) & (h4.p_bh < 0.05)].indicator.tolist() for a in vl.ASSETS},
        counts={a: dict(level_A=int(A0[(A0.asset == a)].level_A.sum())) for a in vl.ASSETS},
    )
    json.dump(summ, open(V / 'summary.json', 'w'), ensure_ascii=False, indent=1)
    print(json.dumps(summ, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    if sys.argv[1] == 'asset':
        asset_run(sys.argv[2])
    elif sys.argv[1] == 'pooled':
        pooled_run()
    elif sys.argv[1] == 'final':
        final_run()
