"""Яку частку мінливості індикаторів складності відтворюють ознаки бази T + E (підрозділ 3.2, внесок груп індикаторів).

Лише дані до тесту і без цілей прогнозу: модель «індикатор ~ ознаки T + E» навчається на навчальній частині першого
валідаційного відрізка [0; v_1 − 301) і оцінюється поза вибіркою на п'яти валідаційних відрізках [v_1; s_тест).
Обробка ознак — як у моделях розділу 3: z-оцінка за навчальною частиною, обрізання ±10 (формула (3.3)); індикатор —
                рівень,
стандартизований за навчальною частиною. Моделі: гребенева регресія (λ за узагальненою перехресною перевіркою) і
градієнтний бустинг на гістограмах (200 дерев, типові параметри, зерно 0). Міра — рангова кореляція Спірмена прогнозу з
індикатором на валідаційних відрізках (ρ); для індикатора береться більше з двох значень (rho_max).
Вхід: features/{A}_raw.parquet, features/ffd_meta.csv, labels/u3/{A}_labels_u.parquet (дати вибірки).
Вихід: analysis/u3/indicator_redundancy.csv і зведення в консолі (медіани за групами, частки ρ ≥ 0,5 і ≥ 0,7).
Запуск: python scripts/55_indicator_redundancy.py
"""

import os, sys, warnings, numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import RidgeCV
from sklearn.ensemble import HistGradientBoostingRegressor

warnings.filterwarnings('ignore')
ROOT = os.environ.get('R3_ROOT', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, 'analysis', 'u3')
FOLD = {'SPX': 250, 'BTC': 183, 'BRENT': 250}
GAP = 301
M = pd.read_csv(os.path.join(ROOT, 'features', 'ffd_meta.csv'))
rows = []
for a in ['SPX', 'BTC', 'BRENT']:
    d = pd.to_datetime(
        pd.read_parquet(os.path.join(ROOT, 'labels', 'u3', f'{a}_labels_u.parquet'), columns=['date'])['date']
    )
    X = pd.read_parquet(os.path.join(ROOT, 'features', f'{a}_raw.parquet'))
    X['date'] = pd.to_datetime(X['date'])
    X = X.set_index('date').sort_index().reindex(d)
    n = len(X)
    ts = int(np.floor(n * 0.8))
    v0 = ts - 5 * FOLD[a]
    tr = np.arange(0, v0 - GAP)
    va = np.arange(v0, ts)
    m = M[M.asset == a]
    TE = list(m[m.group.isin(['T', 'E'])].feature)
    C = m[m.group == 'C']
    A = X[TE].values.astype(float)
    assert np.isfinite(A[tr]).all() and np.isfinite(A[va]).all()
    mu, sd = A[tr].mean(0), A[tr].std(0)
    sd[sd == 0] = 1
    Z = np.clip((A - mu) / sd, -10, 10)
    for c, fam in zip(C.feature, C.family):
        y = X[c].values.astype(float)
        assert np.isfinite(y[tr]).all() and np.isfinite(y[va]).all()
        yz = (y - y[tr].mean()) / (y[tr].std() or 1.0)
        pr = RidgeCV(alphas=[0.1, 1, 10, 100, 1000]).fit(Z[tr], yz[tr]).predict(Z[va])
        pb = (
            HistGradientBoostingRegressor(max_iter=200, early_stopping=False, random_state=0)
            .fit(Z[tr], yz[tr])
            .predict(Z[va])
        )
        rr, rb = spearmanr(pr, yz[va])[0], spearmanr(pb, yz[va])[0]
        r2 = lambda p: 1 - np.sum((yz[va] - p) ** 2) / np.sum((yz[va] - yz[va].mean()) ** 2)
        rows.append(
            dict(
                asset=a,
                indicator=c,
                family=fam,
                n_train=len(tr),
                n_val=len(va),
                rho_ridge=rr,
                rho_gb=rb,
                rho_max=max(rr, rb),
                r2_ridge=r2(pr),
                r2_gb=r2(pb),
            )
        )
    print(a, 'навчальних', len(tr), 'валідаційних', len(va), 'ознак T + E', len(TE), 'індикаторів', len(C), flush=True)
R = pd.DataFrame(rows)
os.makedirs(OUT, exist_ok=True)
R.to_csv(os.path.join(OUT, 'indicator_redundancy.csv'), index=False)
pd.set_option('display.width', 220)
for col in ['rho_ridge', 'rho_gb', 'rho_max']:
    print('\nМедіана', col, 'за групами й активами:')
    print(
        R.pivot_table(index='family', columns='asset', values=col, aggfunc='median')[['SPX', 'BTC', 'BRENT']]
        .round(2)
        .to_string()
    )
print('\nЧастка індикаторів з rho_max ≥ 0,5 / ≥ 0,7:')
print(R.assign(a5=R.rho_max >= 0.5, a7=R.rho_max >= 0.7).groupby('family')[['a5', 'a7']].mean().round(2).to_string())
print(R.assign(a5=R.rho_max >= 0.5, a7=R.rho_max >= 0.7).groupby('asset')[['a5', 'a7']].mean().round(2).to_string())
I = R.groupby(['family', 'indicator']).rho_max.median().reset_index().sort_values(['family', 'rho_max'])
print('\nМедіана rho_max за трьома активами — індикатори:')
print(I.round(2).to_string(index=False))
