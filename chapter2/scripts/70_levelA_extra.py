"""Різниця ендогенних і екзогенних подій і перевірка чутливості S9 (підрозділи 2.2–2.3, гіпотези H1–H2, табл. Г.8).

1. Тест різниці AUC ендогенних і екзогенних подій в об'єднаній вибірці (перестановка міток походження)
   → validation/results_origin_diff_A.csv;
2. S9 — неоднозначні тригери вважаються екзогенними: H1, H2 і тест різниці → validation/sens_S9_A.csv.
Решту результатів дають 40_validation_run.py, 41_sensitivity.py, 50_reaction.py і 66_bubble_groups.py.
Запуск: python scripts/70_levelA_extra.py
"""

import importlib.util, numpy as np, pandas as pd, time
from pathlib import Path

R = Path(__file__).resolve().parents[1]
V = R / 'validation'


def load(name, file):
    """Імпорт скрипта з теки scripts як модуля (назви файлів починаються з цифр)."""
    spec = importlib.util.spec_from_file_location(name, R / 'scripts' / file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


ind = load('ind', '30_indicators.py')
vl = load('vl', '20_validation_lib.py')
vr = load('vr', '40_validation_run.py')
NAMES = ind.ALL_NAMES
H = 60
R_DIFF = 9999
R_S = 1999
S = {a: vr.series(a) for a in vl.ASSETS}
calm = {a: np.flatnonzero(vl.calm_mask(a, H, vr.A_, vr.M_, S[a][1])) for a in vl.ASSETS}
EV = {a: vr.M_[(vr.M_.asset == a) & vr.M_.eligible] for a in vl.ASSETS}
DZ = {c: {a: (lambda d: vl.robust_z(d, d[calm[a]]))(vl.delta_series(S[a][0][c], H)) for a in vl.ASSETS} for c in NAMES}
t0 = time.time()

# 1. різниця ендогенних і екзогенних подій, рівень А
diff = []
for c in NAMES:
    z = DZ[c]
    de = np.concatenate([z[a][EV[a][EV[a].origin == 'endogenous'].i0.values.astype(int)] for a in vl.ASSETS])
    dx = np.concatenate([z[a][EV[a][EV[a].origin == 'exogenous'].i0.values.astype(int)] for a in vl.ASSETS])
    dc = np.concatenate([z[a][calm[a]] for a in vl.ASSETS])
    obs, p = vl.origin_diff_perm(de[~np.isnan(de)], dx[~np.isnan(dx)], dc, R_rep=R_DIFF)
    diff.append(dict(indicator=c, paradigm=vr.PARADIGM[c], auc_endo_minus_exo=obs, p_perm=p))
OD = pd.DataFrame(diff)
OD['p_bh'] = vl.bh(OD.p_perm.values)
OD.to_csv(V / 'results_origin_diff_A.csv', index=False)
print('різниця ендо − екзо (А):', round(time.time() - t0), 'с')
print(OD.sort_values('p_perm').head(8).round(3).to_string())

# 2. S9 на рівні А
T = pd.read_csv(R / 'events' / 'triggers.csv')
amb = set(T[T.decision == 'ambiguous'].event_id)
M2 = vr.M_.copy()
X2 = M2.X | M2.event_id.isin(amb)
M2['origin'] = np.select([M2.B & ~X2, X2 & ~M2.B, M2.B & X2], ['endogenous', 'exogenous', 'mixed'], 'undetermined')
offs = {a: vl.shift_offsets(S[a][1], R_S, min_shift=vl.W[a] + 60, seed=vl.SEED + 1) for a in vl.ASSETS}
rows = []
for c in NAMES:
    z = DZ[c]
    for g, org in [('endo', 'endogenous'), ('exo', 'exogenous')]:
        idx = {a: M2[(M2.asset == a) & M2.eligible & (M2.origin == org)].i0.values.astype(int) for a in vl.ASSETS}
        pos = np.concatenate([z[a][idx[a]] for a in vl.ASSETS])
        neg = np.concatenate([z[a][calm[a]] for a in vl.ASSETS])
        au = vl.auc(pos, neg)
        null = np.empty(R_S)
        for k in range(R_S):
            cs = np.concatenate([z[a][(calm[a] + offs[a][k]) % len(z[a])] for a in vl.ASSETS])
            cs = np.sort(cs[~np.isnan(cs)])
            p = np.concatenate([z[a][(idx[a] + offs[a][k]) % len(z[a])] for a in vl.ASSETS])
            p = p[~np.isnan(p)]
            lo = np.searchsorted(cs, p, 'left')
            hi = np.searchsorted(cs, p, 'right')
            null[k] = np.mean((lo + 0.5 * (hi - lo)) / len(cs))
        rows.append(
            dict(indicator=c, group=g, n_e=int(np.sum(~np.isnan(pos))), auc=au, p_shift=vl.two_sided_p(au, null))
        )
    de = np.concatenate(
        [z[a][M2[(M2.asset == a) & M2.eligible & (M2.origin == 'endogenous')].i0.values.astype(int)] for a in vl.ASSETS]
    )
    dx = np.concatenate(
        [z[a][M2[(M2.asset == a) & M2.eligible & (M2.origin == 'exogenous')].i0.values.astype(int)] for a in vl.ASSETS]
    )
    dc = np.concatenate([z[a][calm[a]] for a in vl.ASSETS])
    obs, p = vl.origin_diff_perm(de[~np.isnan(de)], dx[~np.isnan(dx)], dc, R_rep=R_S)
    rows.append(dict(indicator=c, group='endo−exo', n_e=len(de) + len(dx), auc=obs, p_shift=p))
out = pd.DataFrame(rows)
out['p_bh'] = np.nan
for g, ix in out.groupby('group').groups.items():
    out.loc[ix, 'p_bh'] = vl.bh(out.loc[ix, 'p_shift'].values)
out.to_csv(V / 'sens_S9_A.csv', index=False)
print('S9 (А):', round(time.time() - t0), 'с')
print(pd.crosstab(M2[M2.eligible].asset, M2[M2.eligible].origin))
print(out.groupby('group').apply(lambda d: (int((d.p_bh < 0.05).sum()), int((d.p_shift < 0.05).sum()))))
