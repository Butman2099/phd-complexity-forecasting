"""Описові розрахунки підрозділу 2.2 поза протоколом.

1. Рангові кореляції Спірмена між Δ̃ індикаторів на спокійних точках відліку (три ринки разом і окремо).
2. Ієрархічна кластеризація в межах парадигми: середній зв'язок, відстань 1 − |ρ|, поріг 0,5; представник кластера —
   показник з найбільшою середньою |ρ| з іншими членами.
3. Ефективна кількість незалежних індикаторів M_eff за власними значеннями кореляційної матриці (формула (2.37)).
4. Середні мультифрактальні спектри у вікнах, що закінчуються в τ − 1 і в τ + 19 (рис. 2.11).
5. ROC-криві змін найсильніших ентропійних і мультифрактальних показників в об'єднаній вибірці (рис. 2.12).
6. Дані для табл. 2.8–2.9.
Вхід: indicators/*.parquet, events/*, validation/results_*.csv.
Вихід: validation/ch22_*.csv, ch22_spectra.npz, ch22_summary.json.
Запуск: python scripts/63_ch22_analysis.py
"""

import importlib.util, json, numpy as np, pandas as pd
from pathlib import Path
from scipy.stats import spearmanr
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform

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
NAMES = ind.ALL_NAMES
ENT, MF = ind.ENT_NAMES, ind.MF_NAMES
PAR = {
    **{n: 'ENT' for n in ENT},
    **{n: 'MF' for n in MF},
    **{n: 'RQA' for n in ind.RQA_NAMES},
    **{n: 'NVG' for n in ind.NVG_NAMES},
}

S, calm, EV, DZ = {}, {}, {}, {}
for a in vl.ASSETS:
    I, n = vr.series(a)
    S[a] = (I, n)
    calm[a] = np.flatnonzero(vl.calm_mask(a, H, vr.A_, vr.M_, n))
    EV[a] = vr.M_[(vr.M_.asset == a) & vr.M_.eligible].sort_values('i0')
    DZ[a] = {}
    for c in NAMES + ind.CTRL_NAMES:
        d = vl.delta_series(I[c], H)
        DZ[a][c] = vl.robust_z(d, d[calm[a]])


# ---------------------------------------------------------------- 1–3. кореляції, кластери, M_eff
def corr_matrix(names, assets):
    """Матриця рангових кореляцій Спірмена Δ̃ індикаторів на спокійних точках відліку заданих ринків."""
    X = np.column_stack([np.concatenate([DZ[a][c][calm[a]] for a in assets]) for c in names])
    X = X[~np.isnan(X).any(1)]
    rho = spearmanr(X).statistic
    return pd.DataFrame(rho, index=names, columns=names), len(X)


def meff(rho):
    """Ефективна кількість незалежних індикаторів за власними значеннями кореляційної матриці (формула (2.37))."""
    lam = np.abs(np.linalg.eigvalsh(np.asarray(rho)))
    return float(np.sum((lam >= 1) + (lam - np.floor(lam))))


out_meff = []
for setname, names in [
    ('ENT', ENT),
    ('MF', MF),
    ('ENT+MF', ENT + MF),
    ('RQA', ind.RQA_NAMES),
    ('NVG', ind.NVG_NAMES),
    ('ALL', NAMES),
]:
    for scope, assets in [('pooled', vl.ASSETS)] + [(a, [a]) for a in vl.ASSETS]:
        rho, nobs = corr_matrix(names, assets)
        out_meff.append(
            dict(
                set=setname,
                scope=scope,
                M=len(names),
                M_eff=round(meff(rho), 1),
                n_anchors=nobs,
                mean_abs_rho=float(np.abs(rho.values[np.triu_indices(len(names), 1)]).mean()),
            )
        )
meff_df = pd.DataFrame(out_meff)
meff_df.to_csv(V / 'ch22_meff.csv', index=False)
print(meff_df.to_string())
rho_all, _ = corr_matrix(NAMES, vl.ASSETS)
rho_all.to_csv(V / 'ch22_corr_pooled.csv')
cl_rows = []
for par, names in [('ENT', ENT), ('MF', MF), ('RQA', ind.RQA_NAMES), ('NVG', ind.NVG_NAMES)]:
    r = rho_all.loc[names, names].values
    Dm = 1 - np.abs(r)
    np.fill_diagonal(Dm, 0)
    Z = linkage(squareform(Dm, checks=False), 'average')
    lab = fcluster(Z, t=0.5, criterion='distance')
    for k in np.unique(lab):
        mem = [names[i] for i in np.flatnonzero(lab == k)]
        sc = {m: (np.abs(rho_all.loc[m, mem]).sum() - 1) / max(len(mem) - 1, 1) for m in mem}
        rep = max(sc, key=sc.get)
        for m in mem:
            cl_rows.append(
                dict(
                    paradigm=par,
                    indicator=m,
                    cluster=f'{par}{k}',
                    size=len(mem),
                    representative=(m == rep),
                    mean_abs_rho_in=round(sc[m], 3),
                )
            )
cl = pd.DataFrame(cl_rows)
cl.to_csv(V / 'ch22_clusters.csv', index=False)
for par in ['ENT', 'MF']:
    print(par)
    print(
        cl[cl.paradigm == par]
        .sort_values(['cluster', 'representative'], ascending=[True, False])
        .to_string(index=False)
    )

# ---------------------------------------------------------------- 4. середні спектри
Q = ind.Q


def spec_from_h(h):
    """Мультифрактальний спектр (α, f(α)) з h(q): τ(q) = q·h(q) − 1, α = dτ/dq, f = qα − τ."""
    tau = Q * h - 1
    al = np.gradient(tau, Q, edge_order=2)
    f = Q * al - tau
    return al, f


spec = {}
for a in vl.ASSETS:
    df = pd.read_parquet(R / 'indicators' / f'{a}_indicators.parquet').set_index('t')
    hcols = [c for c in df.columns if c.startswith('h_q')]

    def stack(idx):
        idx = [i for i in idx if i in df.index]
        A, F = zip(*[spec_from_h(df.loc[i, hcols].values.astype(float)) for i in idx])
        return np.array(A), np.array(F)

    ev = EV[a].i0.values.astype(int)
    for lab, idx in [('calm', calm[a] - 1), ('pre', ev - 1), ('post', ev + 19)]:
        A, F = stack(idx)
        for stat, fn in [
            ('mean', np.mean),
            ('q05', lambda x, axis: np.quantile(x, 0.05, axis=axis)),
            ('q95', lambda x, axis: np.quantile(x, 0.95, axis=axis)),
        ]:
            spec[f'{a}_{lab}_alpha_{stat}'] = fn(A, axis=0)
            spec[f'{a}_{lab}_f_{stat}'] = fn(F, axis=0)
        da = A.max(1) - A.min(1)
        spec[f'{a}_{lab}_dalpha'] = da
        print(a, lab, 'n =', len(A), 'Δα median', round(float(np.median(da)), 3))
np.savez(V / 'ch22_spectra.npz', **spec)

# ---------------------------------------------------------------- 5. ROC-криві (об'єднана вибірка, рівень А)
pooled = pd.read_csv(V / 'results_pooled.csv')


def roc(name, group):
    """ROC-крива Δ̃ індикатора: події групи проти спокійних точок трьох ринків."""
    pos = np.concatenate(
        [
            DZ[a][name][(EV[a] if group == 'all' else EV[a][EV[a].origin == group]).i0.values.astype(int)]
            for a in vl.ASSETS
        ]
    )
    neg = np.concatenate([DZ[a][name][calm[a]] for a in vl.ASSETS])
    pos, neg = pos[~np.isnan(pos)], neg[~np.isnan(neg)]
    thr = np.unique(np.concatenate([pos, neg]))[::-1]
    tpr = np.array([0] + [np.mean(pos >= t) for t in thr])
    fpr = np.array([0] + [np.mean(neg >= t) for t in thr])
    return fpr, tpr, vl.auc(pos, neg)


rows = []
sel = {}
for group, gname in [('all', 'all'), ('endogenous', 'endo')]:
    p = pooled[(pooled.group == gname) & (pooled.level == 'raw') & pooled.indicator.isin(ENT + MF)].copy()
    p['strength'] = (p.auc - 0.5).abs()
    top = p.sort_values('strength', ascending=False).indicator.head(3).tolist()
    sel[group] = ['SigmaW'] + top
    for nm in sel[group]:
        fpr, tpr, au = roc(nm, group)
        rows += [dict(group=group, indicator=nm, auc=au, fpr=x, tpr=y) for x, y in zip(fpr, tpr)]
pd.DataFrame(rows).to_csv(V / 'ch22_roc.csv', index=False)
print('ROC:', sel)

# ---------------------------------------------------------------- 6. дані для таблиць
main = pd.read_csv(V / 'results_main.csv')
lt = pd.read_csv(V / 'results_leadtime.csv')
m = main[(main.group == 'all') & main.indicator.isin(ENT + MF)][
    ['asset', 'indicator', 'auc', 'p_bh', 'med_dtilde', 'share_neg']
]
m = m.merge(lt[['asset', 'indicator', 'HR_test', 'FAR_test']], on=['asset', 'indicator'], how='left')
m['HR_FAR'] = m.HR_test - m.FAR_test
m.to_csv(V / 'ch22_t29.csv', index=False)
endo = []
for c in ENT + MF:
    z = np.concatenate([DZ[a][c][EV[a][EV[a].origin == 'endogenous'].i0.values.astype(int)] for a in vl.ASSETS])
    z = z[~np.isnan(z)]
    x = np.concatenate([DZ[a][c][EV[a][EV[a].origin == 'exogenous'].i0.values.astype(int)] for a in vl.ASSETS])
    x = x[~np.isnan(x)]
    endo.append(
        dict(
            indicator=c,
            endo_med=float(np.median(z)),
            endo_share_neg=float(np.mean(z < 0)),
            exo_med=float(np.median(x)),
            exo_share_neg=float(np.mean(x < 0)),
        )
    )
pd.DataFrame(endo).to_csv(V / 'ch22_t27_origin.csv', index=False)
reps = cl[cl.representative & cl.paradigm.isin(['ENT', 'MF'])].indicator.tolist()
t28 = pooled[pooled.indicator.isin(sorted(set(reps + ['dAlpha', 'hFI'])))].pivot_table(
    index='indicator', columns=['level', 'group'], values='auc'
)
t28.to_csv(V / 'ch22_t28.csv')
print(t28.round(2).to_string())
json.dump(
    dict(roc_selection=sel, representatives=reps), open(V / 'ch22_summary.json', 'w'), ensure_ascii=False, indent=1
)
