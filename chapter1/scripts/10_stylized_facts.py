"""Описова статистика, тести і просідання трьох ринків (підрозділи 1.1 і 1.2, табл. 1.2 і 1.4).

Дані розділу 1 завантажено 16.09.2026: S&P 500 до 15.09.2026, BTC-USD з 17.09.2014 до 16.09.2026, Brent до 09.09.2026.
Це ті самі ряди, що й у розділі 2, лише коротші, тому скрипт бере ряди розділу 2 і обрізає їх (функція load). Для
BTC-USD версія від 16.09.2026 відрізнялася двома значеннями: ще не було ціни за 15.09.2026, а ціна за 16.09.2026 не
була остаточною; обидві відмінності задано явно (VINTAGE_BTC). З ключем --final береться остаточний ряд BTC-USD: тоді
кількість доходностей дорівнює 4 382 замість 4 381, стандартне відхилення 3,485 замість 3,486, асиметрія −0,71 замість
−0,70, статистика Жарка–Бера 26 476 замість 26 460; решта надрукованих значень не змінюється.

Вхід: ../chapter2/data/series_SPX.csv, series_BTC.csv (chapter2/scripts/01_data.py), brent_eia_rbrte.csv.
Вихід: results/stylized_facts.json (табл. 1.2 і розрахункові рядки табл. 1.4), results/drawdowns.csv (найглибші
просідання, наведені в тексті підрозділу 1.2).
Запуск: python scripts/10_stylized_facts.py [--final]
"""

import json, os, sys, warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.tsa.stattools import adfuller

warnings.filterwarnings('ignore', category=FutureWarning)  # statsmodels попереджає про майбутній формат результатів

R = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get('R2_ROOT', R.parent / 'chapter2')) / 'data'
OUT = R / 'results'

VINTAGE_BTC = {'missing': '2026-09-15', 'last_date': '2026-09-16', 'last_close': 75845.53125}
PERIOD = {
    'SPX': ('1950-01-03', '2026-09-15'),
    'BTC': ('2014-09-17', '2026-09-16'),
    'BRENT': ('1987-05-20', '2026-09-09'),
}
ANN = {'SPX': 252, 'BTC': 365, 'BRENT': 252}  # днів у році для переведення волатильності в річну
YEAR = {'SPX': 250, 'BTC': 365, 'BRENT': 250}  # ширина «річного» ковзного вікна, днів
HILL_SHARE = 0.025  # частка найбільших спостережень в оцінці Хілла


def load(asset, final=False):
    """Ряд цін закриття активу за період, використаний у розділі 1."""
    name = 'brent_eia_rbrte.csv' if asset == 'BRENT' else f'series_{asset}.csv'
    p = pd.read_csv(DATA / name, parse_dates=['date']).set_index('date')['close'].astype(float)
    p = p.loc[slice(*PERIOD[asset])]
    if asset == 'BTC' and not final:
        p = p.drop(pd.Timestamp(VINTAGE_BTC['missing']))
        p[pd.Timestamp(VINTAGE_BTC['last_date'])] = VINTAGE_BTC['last_close']
    return p


def hill(x, n):
    """Оцінка Хілла показника хвоста за HILL_SHARE найбільших додатних значень x (n — довжина всього ряду)."""
    x = np.sort(x[x > 0])[::-1]
    k = max(int(HILL_SHARE * n), 10)
    return 1 / np.mean(np.log(x[:k] / x[k])), k


def dfa(x):
    """Показник Херста методом DFA першого порядку: 20 логарифмічно рівновіддалених масштабів від 10 до N/10."""
    scales = np.unique(np.logspace(np.log10(10), np.log10(len(x) // 10), 20).astype(int))
    y = np.cumsum(x - np.mean(x))
    fluct = []
    for s in scales:
        segments, t = y[: len(y) // s * s].reshape(-1, s), np.arange(s)
        fluct.append(np.sqrt(np.mean([np.mean((g - np.polyval(np.polyfit(t, g, 1), t)) ** 2) for g in segments])))
    return np.polyfit(np.log(scales), np.log(fluct), 1)[0]


def describe(asset, p):
    """Усі характеристики одного ринку для табл. 1.2 і 1.4."""
    r = np.log(p).diff().dropna()
    jb = stats.jarque_bera(r)
    adf_p, adf_r = adfuller(np.log(p), regression='ct', autolag='AIC'), adfuller(r, regression='c', autolag='AIC')
    lb = acorr_ljungbox(r, lags=[10], return_df=True).iloc[0]
    lb_abs = acorr_ljungbox(r.abs(), lags=[10], return_df=True).iloc[0]
    arch = het_arch(r - r.mean(), nlags=10)
    left, k = hill(-r.values, len(r))
    right, _ = hill(r.values, len(r))
    z = (r - r.mean()) / r.std()
    vol = r.rolling(YEAR[asset]).std() * np.sqrt(ANN[asset]) * 100
    dd = p / p.cummax() - 1
    return dict(
        start=str(p.index[0].date()), end=str(p.index[-1].date()), N=len(r),
        mean_pct=100 * r.mean(), sd_pct=100 * r.std(), ann_vol_pct=100 * r.std() * np.sqrt(ANN[asset]),
        skew=stats.skew(r), exkurt=stats.kurtosis(r),
        min_pct=100 * r.min(), min_date=str(r.idxmin().date()), max_pct=100 * r.max(), max_date=str(r.idxmax().date()),
        share_3sd_pct=100 * (z.abs() > 3).mean(),
        JB=jb.statistic, JB_p=jb.pvalue, ADF_lnP=adf_p[0], ADF_lnP_p=adf_p[1], ADF_r=adf_r[0], ADF_r_p=adf_r[1],
        LB_r=lb.lb_stat, LB_r_p=lb.lb_pvalue, LB_abs=lb_abs.lb_stat, LB_abs_p=lb_abs.lb_pvalue, ARCH=arch[0], ARCH_p=arch[1],
        hill_left=left, hill_right=right, hill_k=k, H_r=dfa(r.values), H_abs=dfa(np.abs(r.values)),
        roll_vol_min=vol.min(), roll_vol_max=vol.max(), maxDD_pct=100 * dd.min(), maxDD_date=str(dd.idxmin().date()),
        weekend_share_pct=100 * (p.index.dayofweek >= 5).mean(),
    )  # fmt: skip


# падіння, названі в тексті підрозділу 1.2: період, у якому шукають пік і наступне дно
NAMED = {
    'BTC': [('2017-11-01', '2018-12-31'), ('2020-02-01', '2020-03-31'), ('2021-04-01', '2021-07-31'),
            ('2021-11-01', '2022-11-30'), ('2025-10-01', '2026-06-30')],
    'BRENT': [('1990-09-01', '1991-02-28'), ('2008-07-01', '2008-12-31'), ('2014-06-01', '2016-01-31'),
              ('2020-01-01', '2020-04-30'), ('2026-04-01', '2026-07-31')],
}  # fmt: skip


def drawdowns(asset, p):
    """Пік, дно і глибина падінь, названих у тексті підрозділу 1.2."""
    rows = []
    for a, b in NAMED.get(asset, []):
        s = p.loc[a:b]
        peak = s.idxmax()
        low = s.loc[peak:].idxmin()
        rows.append(
            dict(
                asset=asset,
                peak=peak.date(),
                peak_price=s[peak],
                trough=low.date(),
                trough_price=s[low],
                drop_pct=100 * (s[low] / s[peak] - 1),
            )
        )
    return rows


def main(final=False):
    OUT.mkdir(exist_ok=True)
    out, falls = {}, []
    for a in ('SPX', 'BTC', 'BRENT'):
        p = load(a, final)
        out[a] = {k: (v if isinstance(v, (str, int)) else float(v)) for k, v in describe(a, p).items()}
        falls += drawdowns(a, p)
    json.dump(out, open(OUT / 'stylized_facts.json', 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    pd.DataFrame(falls).to_csv(OUT / 'drawdowns.csv', index=False)
    print(pd.DataFrame(out).to_string())
    print(pd.DataFrame(falls).round(2).to_string(index=False))


if __name__ == '__main__':
    main('--final' in sys.argv[1:])
