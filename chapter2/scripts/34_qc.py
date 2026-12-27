"""Контроль якості розрахованих індикаторів (перевірка перед аналізом; у тексті дисертації не наводиться).

Для кожного ринку й індикатора: частка пропусків, частка незмінних значень, діапазон, медіанна абсолютна денна зміна,
стрибок на межі джерел BTC (17.09.2014) в одиницях типової денної зміни; рисунок динаміки 8 індикаторів (по два на
парадигму) для трьох ринків з позначеними подіями.
Вихід: indicators/qc_summary.csv, fig/qc_indicators.png.
Запуск: python scripts/34_qc.py
"""

import importlib.util, numpy as np, pandas as pd, matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path

R = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('ind', R / 'scripts' / '30_indicators.py')
ind = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ind)
NAMES = ind.ALL_NAMES + ind.CTRL_NAMES
M = pd.read_csv(R / 'events' / 'catalog_main_final.csv', parse_dates=['t0'])
rows = []
D = {}
for a in ['SPX', 'BTC', 'BRENT']:
    df = pd.read_parquet(R / 'indicators' / f'{a}_indicators.parquet')
    D[a] = df
    splice = df.index[df.date == pd.Timestamp('2014-09-17')] if a == 'BTC' else []
    for nm in NAMES + ['MFlin_' + c for c in ind.MF_NAMES]:
        x = df[nm].values.astype(float)
        dx = np.abs(np.diff(x))
        med = np.nanmedian(dx)
        jump = (np.abs(x[splice[0]] - x[splice[0] - 1]) / med) if len(splice) and med > 0 else np.nan
        rows.append(
            dict(
                asset=a,
                indicator=nm,
                n=len(x),
                nan_share=np.isnan(x).mean(),
                const_share=np.mean(dx == 0),
                min=np.nanmin(x),
                median=np.nanmedian(x),
                max=np.nanmax(x),
                med_abs_daily_change=med,
                splice_jump_in_med_changes=jump,
            )
        )
Q = pd.DataFrame(rows)
Q.to_csv(R / 'indicators' / 'qc_summary.csv', index=False)
pd.set_option('display.width', 220)
pd.set_option('display.max_rows', 400)
print(Q[(Q.nan_share > 0) | (Q.const_share > 0.5)].round(4).to_string())
print(
    'BTC splice jumps > 5 typical changes:',
    Q[(Q.asset == 'BTC') & (Q.splice_jump_in_med_changes > 5)][['indicator', 'splice_jump_in_med_changes']]
    .round(1)
    .to_string(),
)

plt.rcParams.update(
    {
        'font.family': 'Liberation Serif',
        'font.size': 8,
        'axes.titlesize': 8.5,
        'xtick.labelsize': 7,
        'ytick.labelsize': 7,
        'axes.linewidth': 0.5,
    }
)
SHOW = ['SampEn', 'PermEn', 'dAlpha', 'hFI', 'RR', 'DET', 'Energy', 'ApLen']
COL = {'SPX': '#1f3b73', 'BTC': '#b35806', 'BRENT': '#1b7837'}
fig, axs = plt.subplots(len(SHOW), 3, figsize=(17 / 2.54, 22 / 2.54), sharex='col')
for j, a in enumerate(['SPX', 'BTC', 'BRENT']):
    df = D[a]
    ev = M[M.asset == a]
    for i, nm in enumerate(SHOW):
        ax = axs[i, j]
        ax.plot(df.date, df[nm], color=COL[a], lw=0.35)
        for r in ev.itertuples():
            ax.axvline(r.t0, color='0.55' if r.cls == 'critical' else 'k', lw=0.35, alpha=0.6)
        if j == 0:
            ax.set_ylabel(nm, fontsize=7.5)
        if i == 0:
            ax.set_title({'SPX': 'S&P 500', 'BTC': 'BTC-USD', 'BRENT': 'Brent'}[a])
fig.tight_layout()
fig.savefig(R / 'fig' / 'qc_indicators.png', dpi=200)
plt.close(fig)
print('ok')
