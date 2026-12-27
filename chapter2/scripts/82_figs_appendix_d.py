"""Рисунки Д.1–Д.12 додатка Д: динаміка всіх 78 індикаторів складності трьох ринків.

Показники згруповано за групами схожості підрозділів 2.2–2.3 (G1–G9 і окремі показники X1, X2;
validation/ch22_simgroups.csv,
67_event_profiles.py); на панелі — не більше чотирьох показників. Кожен ряд нормовано min–max за всім рядом активу;
обернені члени групи (знак −1) показано як 1 − x̃; hFI і α_CF — після десяткового логарифмування. Вертикальні лінії —
початки головних подій (суцільні — крахи, пунктир — критичні події).
Рисунки: Д.1–Д.3 — ентропії, Д.4–Д.6 — мультифрактальні показники, Д.7–Д.9 — RQA, Д.10–Д.12 — граф видимості
(у кожній трійці — S&P 500, BTC-USD, Brent). Стиль — common/figstyle.py.
Вхід: indicators/*_indicators.parquet, data/series_*.csv, events/catalog_main_final.csv, validation/ch22_simgroups.csv.
Вихід: fig/figD_01.png … figD_12.png.
Запуск: python scripts/82_figs_appendix_d.py
"""

import sys, numpy as np, pandas as pd
from pathlib import Path
import matplotlib as mpl

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R.parent / 'common'))
import figstyle as dp
from matplotlib.ticker import FuncFormatter, LogLocator, NullLocator, FixedLocator
import matplotlib.dates as mdates

OUT = R / 'fig'
OUT.mkdir(parents=True, exist_ok=True)
NM = {
    'dAlpha': 'Δα',
    'dF': 'Δf',
    'AlphaMax': 'α$_{\\mathrm{max}}$',
    'AlphaMin': 'α$_{\\mathrm{min}}$',
    'AlphaMean': 'α$_{\\mathrm{mean}}$',
    'Alpha0': 'α$_0$',
    'dAlphaR': 'Δα$_R$',
    'dAlphaL': 'Δα$_L$',
    'Asym': 'A',
    'dS': 'ΔS',
    'D1': 'D$_1$',
    'D2': 'D$_2$',
    'hFI': 'hFI',
    'AlphaCF': 'α$_{\\mathrm{CF}}$',
    'Carea': 'C$_{\\mathrm{area}}$',
    'dDL': 'ΔD$_L$',
    'dDR': 'ΔD$_R$',
    'Wavg': 'W$_{\\mathrm{avg}}$',
    'DETRR': 'DET/RR',
    'LAMDET': 'LAM/DET',
}
LOG = {'hFI', 'AlphaCF'}
COLS = [dp.C_BLUE, dp.C_RED, dp.C_GREEN, dp.C_ORANGE, dp.C_VIOLET]
ASSETS = [('SPX', 'S&P 500', 250), ('BTC', 'BTC-USD', 100), ('BRENT', 'Brent', 250)]
YEAR_STEP = {'SPX': 10, 'BTC': 2, 'BRENT': 5}
W_CM, H_CM, FSD = dp.FULL, 21.5, dp.FS_DENSE
FST = 10  # назви панелей і легенди (щільний рисунок: 9–10 пт)
BOX = dict(
    boxstyle='square,pad=0.18', fc='white', ec='black', lw=0.5, alpha=1
)  # білий фон з чорним контуром під підписами


def mk_legend(ax, h, l, ncol, rows1=True):
    lg = ax.legend(
        h,
        l,
        loc='upper right',
        ncol=ncol,
        frameon=True,
        facecolor='white',
        edgecolor='black',
        framealpha=1,
        fancybox=False,
        borderpad=0.25,
        handlelength=1.4,
        handletextpad=0.4,
        columnspacing=1.0,
        borderaxespad=0.35,
        fontsize=FST,
        labelspacing=0.15,
    )
    lg.set_zorder(7)
    lg.get_frame().set_linewidth(0.5)
    for hh in lg.legend_handles:
        hh.set_linewidth(1.6)
        hh.set_alpha(1)
    return lg


MAXL = 4  # не більше чотирьох ліній на панелі

sg = pd.read_csv(R / 'validation' / 'ch22_simgroups.csv').sort_values(['group', 'rho_rep'], ascending=[True, False])


def members(g):
    return list(sg[sg.group == g].itertuples())


def split(lst, k=MAXL):
    n = int(np.ceil(len(lst) / k))
    q, r = divmod(len(lst), n)
    out, i = [], 0
    for j in range(n):
        m = q + (1 if j < r else 0)
        out.append(lst[i : i + m])
        i += m
    return out


X1 = {r.indicator: r for r in members('X1')}
X2 = {r.indicator: r for r in members('X2')}
# склад рисунків: (ключ, назва групи для підпису панелі, члени)
FIGS = {
    'ent': [('G1', m) for m in split(members('G1'))]
    + [('G2', members('G2')), ('G3', members('G3')), ('X1', [X1[c] for c in ['SyDyEn', 'BubbEn', 'IncrEn', 'GridEn']])],
    'mf': [('G4', m) for m in split(members('G4'))]
    + [('G5', m) for m in split(members('G5'), 3)]
    + [('G6', members('G6')), ('X1', [X1['hFI']])],
    'rqa': [('G7', m) for m in split(members('G7'))] + [('G8', members('G8')), ('X2', [X2['WVDiv']])],
    'nvg': [('G9', m) for m in split(members('G9'))] + [('X2', [X2['Assort'], X2['SqClust']])],
}
GN = dict(zip(sg.group, sg.group_name))
GN['X1'] = GN['X2'] = 'окремі показники'
cnt = {}
for fam, panels in FIGS.items():
    for g, _ in panels:
        cnt[(fam, g)] = cnt.get((fam, g), 0) + 1
assert sorted(r.indicator for p in FIGS.values() for _, m in p for r in m) == sorted(
    sg.indicator
), 'кожен показник — рівно один раз'


def label(r):
    s = NM.get(r.indicator, r.indicator)
    if r.indicator in LOG:
        s = 'lg ' + s
    return s + (' (−)' if r.sign < 0 else '')


def pfmt(v, pos=None):
    return (f'{v:g}' if v >= 1 else f'{v:.2g}').replace('.', ',')


dp.setup(minor=False)
mpl.rcParams.update(
    {
        'xtick.labelsize': FSD,
        'ytick.labelsize': FSD,
        'legend.fontsize': FSD,
        'axes.linewidth': 0.5,
        'xtick.major.size': 2.0,
        'ytick.major.size': 2.0,
        'xtick.major.pad': 1.5,
        'ytick.major.pad': 1.5,
    }
)
cat = pd.read_csv(R / 'events' / 'catalog_main_final.csv', parse_dates=['t0'])
n = 0
for fam, panels in FIGS.items():
    for a, an, W in ASSETS:
        n += 1
        ind = pd.read_parquet(R / 'indicators' / f'{a}_indicators.parquet')
        px = pd.read_csv(R / 'data' / f'series_{a}.csv', parse_dates=['date'])
        px = px[px.date >= ind.date.min()]
        ev = cat[cat.asset == a]
        nr = len(panels) + 1
        hr = [0.7] + [1.0] * len(panels)
        f, axs = dp.subplots(nr, 1, w_cm=W_CM, h_cm=H_CM, sharex=True, gridspec_kw={'height_ratios': hr})
        f.get_layout_engine().set(w_pad=0.01, h_pad=0.01, hspace=0.012)
        seen = {}
        heads = []
        for k, ax in enumerate(axs):
            for _, e in ev.iterrows():
                cr = e.cls == 'crash'
                ax.axvline(
                    e.t0,
                    color=dp.C_GRAY if cr else dp.C_LGRAY,
                    lw=0.6 if cr else 0.45,
                    ls='-' if cr else (0, (3, 2)),
                    zorder=1,
                )
            ax.tick_params(which='both', top=False, right=False)
            ax.xaxis.set_major_locator(mdates.YearLocator(YEAR_STEP[a]))
            ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
            ax.set_xlim(ind.date.min(), ind.date.max())
            if k == 0:
                ax.plot(px.date, px.close, color=dp.INK, lw=0.5, zorder=2)
                ax.set_yscale('log')
                ax.yaxis.set_major_locator(LogLocator(base=10, numticks=6))
                ax.yaxis.set_minor_locator(NullLocator())
                ax.yaxis.set_major_formatter(FuncFormatter(pfmt))
                ax.text(
                    0.008,
                    0.9,
                    f'{an}: ціна закриття',
                    transform=ax.transAxes,
                    ha='left',
                    va='top',
                    fontsize=FST,
                    bbox=BOX,
                    zorder=7,
                )
                continue
            g, mem = panels[k - 1]
            seen[g] = seen.get(g, 0) + 1
            part = f' ({seen[g]}/{cnt[(fam, g)]})' if cnt[(fam, g)] > 1 else ''
            title = (
                f'{g}: {GN[g]}' if g.startswith('G') else ('Окремі показники' if len(mem) > 1 else 'Окремий показник')
            ) + part
            for j, r in enumerate(mem):
                y = ind[r.indicator].to_numpy(float)
                if r.indicator in LOG:
                    y = np.log10(y)
                y = (y - np.nanmin(y)) / (np.nanmax(y) - np.nanmin(y))
                if r.sign < 0:
                    y = 1 - y
                ax.plot(ind.date, y, color=COLS[j], lw=0.4, alpha=0.85, zorder=3 + (len(mem) - j), label=label(r))
            ax.set_ylim(-0.04, 1.48)
            ax.yaxis.set_major_locator(FixedLocator([0, 0.5, 1]))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, p: dp.comma(v)))
            ttl = ax.text(
                0.008, 0.94, title, transform=ax.transAxes, ha='left', va='top', fontsize=FST, bbox=BOX, zorder=7
            )
            h, l = ax.get_legend_handles_labels()
            lg = mk_legend(ax, h, l, len(mem))
            heads.append((ax, ttl, lg, len(mem)))
        for ax in axs[:-1]:
            ax.tick_params(labelbottom=False)
        f.canvas.draw()
        rd = f.canvas.get_renderer()  # легенда, що наїжджає на назву панелі, — у два рядки
        for ax, ttl, lg, m in heads:
            if ttl.get_window_extent(rd).x1 + 6 > lg.get_window_extent(rd).x0 and m > 2:
                h, l = ax.get_legend_handles_labels()
                lg.remove()
                lg = mk_legend(ax, h, l, int(np.ceil(m / 2)))
                ax.set_ylim(-0.04, 1.78)  # два рядки легенди — більший запас угорі
                print('  легенда у два рядки:', ttl.get_text())
        path = OUT / f'figD_{n:02d}.png'
        dp.save(f, path)
print('панелей:', {k: len(v) for k, v in FIGS.items()})
