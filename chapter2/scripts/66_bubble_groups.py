"""Події з ознакою бульбашки B проти подій без неї — описовий аналіз поза протоколом (підрозділи 2.2–2.3, рис. 2.20).

Групи: події з ознакою B (ендогенні і змішані, 19) і без неї (75), а також змішані (8) і невизначені (46) окремо.
Статистика — Δ̃ (формула (2.30)) і залишок після вилучення лінійного впливу контрольних величин вікна (типово σ_W і K_W;
з CTRLS=SigmaW,KurtW,RetW SUF=_trend — ще й доходності вікна); об'єднана вибірка трьох ринків, тест циклічного зсуву
з R = 1 999, поправка БХ у сім'ї з 78 індикаторів.
Вихід: validation/bubble_groups.csv і bubble_groups_trend.csv — входи перевірки 93_p4_run.py (підтверджувальна сім'я
і напрями), їхні контрольні суми записано в p4_lock.json.
Запуск: python scripts/66_bubble_groups.py
        CTRLS=SigmaW,KurtW,RetW SUF=_trend python scripts/66_bubble_groups.py
"""

import importlib.util, os, numpy as np, pandas as pd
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
H = 60
RS = 1999
NAMES = ind.ALL_NAMES
CTRLS = os.environ.get('CTRLS', 'SigmaW,KurtW').split(',')
SUF = os.environ.get('SUF', '')  # перевірка: CTRLS=SigmaW,KurtW,RetW SUF=_trend
S, calm, EV, offs = {}, {}, {}, {}
for a in vl.ASSETS:
    I, n = vr.series(a)
    S[a] = (I, n)
    calm[a] = np.flatnonzero(vl.calm_mask(a, H, vr.A_, vr.M_, n))
    EV[a] = vr.M_[(vr.M_.asset == a) & vr.M_.eligible]
    o = vl.shift_offsets(n, RS, min_shift=vl.W[a] + H, seed=vl.SEED + 61)
    if len(o) < RS:
        o = np.concatenate([o, np.random.default_rng(vl.SEED + 62).choice(o, RS - len(o))])
    offs[a] = o
G_ALL = {
    'bubble': lambda e: e.origin.isin(['endogenous', 'mixed']),
    'no_bubble': lambda e: ~e.origin.isin(['endogenous', 'mixed']),
    'mixed': lambda e: e.origin == 'mixed',
    'undetermined': lambda e: e.origin == 'undetermined',
}
G = G_ALL if not SUF else {k: G_ALL[k] for k in ['bubble', 'no_bubble']}
gidx = {g: {a: EV[a][f(EV[a])].i0.values.astype(int) for a in vl.ASSETS} for g, f in G.items()}
rows = []
for c in NAMES:
    for lab in ['raw', 'res']:
        Z = {}
        for a in vl.ASSETS:
            I, n = S[a]
            d = vl.delta_series(I[c], H)
            if lab == 'res':
                d = vl.residualize(d, [vl.delta_series(I[k], H) for k in CTRLS], calm[a])
            Z[a] = vl.robust_z(d, d[calm[a]])
        null = {g: np.empty(RS) for g in G}
        for k in range(RS):
            cs = np.concatenate([Z[a][(calm[a] + offs[a][k]) % len(Z[a])] for a in vl.ASSETS])
            cs = np.sort(cs[~np.isnan(cs)])
            for g in G:
                p = np.concatenate([Z[a][(gidx[g][a] + offs[a][k]) % len(Z[a])] for a in vl.ASSETS])
                p = p[~np.isnan(p)]
                lo = np.searchsorted(cs, p, 'left')
                hi = np.searchsorted(cs, p, 'right')
                null[g][k] = np.mean((lo + 0.5 * (hi - lo)) / len(cs))
        neg = np.concatenate([Z[a][calm[a]] for a in vl.ASSETS])
        for g in G:
            pos = np.concatenate([Z[a][gidx[g][a]] for a in vl.ASSETS])
            au = vl.auc(pos, neg)
            rows.append(
                dict(
                    indicator=c,
                    group=g,
                    level=lab,
                    n_e=int(np.sum(~np.isnan(pos))),
                    auc=au,
                    p_shift=vl.two_sided_p(au, null[g]),
                )
            )
df = pd.DataFrame(rows)
df['p_bh'] = np.nan
for (g, lab), idx in df.groupby(['group', 'level']).groups.items():
    df.loc[idx, 'p_bh'] = vl.bh(df.loc[idx, 'p_shift'].values)
df.to_csv(R / 'validation' / f'bubble_groups{SUF}.csv', index=False)
print(
    df.groupby(['group', 'level'])
    .apply(
        lambda x: pd.Series(dict(n=int(x.n_e.max()), nom=int((x.p_shift < 0.05).sum()), bh=int((x.p_bh < 0.05).sum())))
    )
    .to_string()
)
