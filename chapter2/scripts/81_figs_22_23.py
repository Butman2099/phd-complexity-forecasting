"""Рисунки 2.6–2.20 підрозділів 2.2–2.3.

  2.6, 2.13          — рангові кореляції змін Δ̃ на спокійних точках відліку, упорядковані за групами схожості;
  2.7–2.9, 2.16–2.18 — нормовані значення ціни і показників груп схожості навколо ключових подій (а — ентропії, б — MF);
  2.10, 2.19         — медіанні нормовані профілі груп для крахів і критичних подій трьох ринків;
  2.11 (а, б)        — мультифрактальні спектри і ширина спектра в спокійних, передкризових і кризових вікнах;
  2.12 (а, б)        — ROC-криві змін найсильніших ентропійних і мультифрактальних показників;
  2.14 (а–г)         — фазові портрети і рекурентні діаграми шести подій;
  2.15 (а, б)        — зв'язки природного графа видимості двох подій;
  2.20 (а, б)        — AUC змін 78 індикаторів перед подіями і реакції на подію.
Кожна частина — окремий файл fig/fig2_N{a,b,...}.png. Стиль — common/figstyle.py.
Вхід — результати скриптів 63, 66, 67, 72 і 40, 50 (validation/), ряди і каталог подій. Числа на рис. 2.14, 2.15, 2.20
звіряються з validation/ch23_*.csv (72_ch23_windows.py), тож 72 запускається раніше.
Запуск: python scripts/81_figs_22_23.py [2_6,2_7,...]   (без аргументу — усі рисунки)
"""

import importlib.util, sys
from pathlib import Path
import numpy as np, pandas as pd

R = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(R / 'scripts'), str(R.parent / 'common')]
import figstyle as D
import matplotlib, matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, TwoSlopeNorm
from matplotlib.patches import Rectangle, Patch
from matplotlib.lines import Line2D

ONLY = sys.argv[1].split(',') if len(sys.argv) > 1 else None


def want(k):
    return ONLY is None or k in ONLY


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, R / 'scripts' / file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


D.setup()
V, F = R / 'validation', R / 'fig'
CM = D.CM
INK = D.INK
GREY = '#8f8f8f'
C_CRASH, C_CRIT = D.C_RED, D.C_BLUE
DIV = LinearSegmentedColormap.from_list('div', ['#2a5ca8', '#f2f1ee', '#b2302b'])
PCOL = {'ENT': D.C_BLUE, 'MF': D.C_ORANGE, 'RQA': D.C_GREEN, 'NVG': D.C_VIOLET}
PNAME = {'ENT': 'ентропії', 'MF': 'MF-DFA', 'RQA': 'RQA', 'NVG': 'граф видимості'}
LAB = {
    'dAlpha': r'$\Delta\alpha$',
    'Asym': 'A',
    'Alpha0': r'$\alpha_0$',
    'D2': r'$D_2$',
    'Carea': r'$C_{area}$',
    'AlphaCF': r'$\alpha_{CF}$',
    'dS': r'$\Delta S$',
    'dF': r'$\Delta f$',
    'Wavg': r'$W_{avg}$',
    'DETRR': 'DET/RR',
    'LAMDET': 'LAM/DET',
    'AlphaMax': r'$\alpha_{\max}$',
    'AlphaMin': r'$\alpha_{\min}$',
    'AlphaMean': r'$\alpha_{mean}$',
    'dAlphaR': r'$\Delta\alpha_R$',
    'dAlphaL': r'$\Delta\alpha_L$',
    'D1': r'$D_1$',
    'dDL': r'$\Delta D_L$',
    'dDR': r'$\Delta D_R$',
}
GN = {
    'G1': 'G1 ентропії\nрегулярності',
    'G2': 'G2 порядкові\nентропії',
    'G3': 'G3 ентропії\nрізноманітності',
    'G4': 'G4 ширина\nспектра',
    'G5': 'G5 положення\nспектра',
    'G6': 'G6 асиметрія\nспектра',
    'G7': 'G7 детермінізм\n(RQA)',
    'G8': 'G8 щільність\nрекурентностей',
    'G9': 'G9 граф\nвидимості',
}
ANAME = {'SPX': 'S&P 500', 'BTC': 'BTC-USD', 'BRENT': 'Brent'}
CLS = {'crash': 'крах', 'critical': 'критична'}
KEY = {
    'BTC': ['BTC-05', 'BTC-15', 'BTC-18', 'BTC-24'],
    'SPX': ['SPX-23', 'SPX-31', 'SPX-36', 'SPX-42'],
    'BRENT': ['BRENT-02', 'BRENT-15', 'BRENT-16', 'BRENT-17'],
}
# профілі подій і групи схожості (67_event_profiles.py)
P = np.load(V / 'ch22_profiles.npz')
ks = P['ks']
G = pd.read_csv(V / 'ch22_simgroups.csv', dtype={'part': str})
GORDER = list(dict.fromkeys(G.group))
GR = [(k, G[G.group == k].group_name.iloc[0], G[G.group == k].indicator.tolist()) for k in GORDER]
PARTG = {pt: [k for k in GORDER if G[G.group == k].part.iloc[0] == pt] for pt in ['2.2', '2.3']}
CAT = pd.read_csv(R / 'events' / 'catalog_main_final.csv', parse_dates=['t0', 't1'])
MEM = {k: m for k, _, m in GR}


def ev_index(a, eid):
    return int(np.flatnonzero(P[f'{a}_events'] == eid)[0])


def boot_ci_median(X, B=2000, q=(2.5, 97.5), seed=20261014):
    """95 % бутстреп-інтервал медіани за подіями для кожного k (перевибірка подій з поверненням)."""
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    idx = rng.integers(0, n, (B, n))
    with np.errstate(all='ignore'):
        meds = np.nanmedian(X[idx], axis=1)
    return np.nanpercentile(meds, q, axis=0)


f2 = lambda x: (f'{x:.2f}').replace('.', ',').replace('-', '−')
f1 = lambda x: (f'{x:.1f}').replace('.', ',').replace('-', '−')
THOUS = matplotlib.ticker.FuncFormatter(lambda x, _: f'{x:,.0f}'.replace(',', '\u2009').replace('-', '−'))


def nform(n):
    w = (
        'ребро'
        if n % 10 == 1 and n % 100 != 11
        else 'ребра' if n % 10 in (2, 3, 4) and n % 100 not in (12, 13, 14) else 'ребер'
    )
    return f'{n:,}'.replace(',', '\u2009') + ' ' + w


def axes_cm(fig, x, y_top, w, h, FW, FH, **kw):
    """Вісь у сантиметрах: x — від лівого краю, y_top — від верхнього краю рисунка."""
    return fig.add_axes([x / FW, 1 - (y_top + h) / FH, w / FW, h / FH], **kw)


def mark(ax, T):
    ax.axvspan(0, T, color=D.C_ORANGE, alpha=0.15, lw=0)
    ax.axvline(0, color=INK, lw=0.8)
    ax.axvline(-60, color=GREY, lw=0.6, ls=(0, (2, 2)))


def y01(ax, show):
    ax.set_ylim(-0.05, 1.05)
    ax.set_yticks([0, 0.5, 1])
    ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    if show:
        ax.set_yticklabels(['0', '', '1'])
        tl = ax.get_yticklabels()
        tl[0].set_va('bottom')
        tl[2].set_va('top')
    else:
        ax.tick_params(labelleft=False)


def rowlab(fig, x_cm, y_cm, s, FW, FH):
    fig.text(x_cm / FW, 1 - y_cm / FH, s, ha='right', va='center', fontsize=D.FS_SMALL, linespacing=1.05)


def xticks_days(ax, show):
    ax.set_xlim(ks[0], ks[-1])
    ax.set_xticks([-100, 0, 100])
    ax.xaxis.set_minor_locator(matplotlib.ticker.MultipleLocator(50))
    if not show:
        ax.tick_params(labelbottom=False)


# ============================================================ 2.6, 2.13: кореляції за групами схожості
def corr_heatmap(fname, part):
    rho = pd.read_csv(V / 'ch22_corr_pooled.csv', index_col=0)
    Gp = G[G.part == part]
    order = Gp.indicator.tolist()
    sg = Gp.sign.values
    n = len(order)
    M = rho.loc[order, order].values * np.outer(sg, sg)
    wide = n >= 40  # рис. 2.13: довші назви мір і легенда «граф видимості»
    cell = 0.297 if wide else 0.33
    fs = 9 if wide else 9.5
    FW = D.FULL
    L, T_, Bm = (1.82, 0.75, 1.878) if wide else (1.55, 0.75, 1.55)  # розмір рисунка 2.13 той самий: 16,5 × 14,805 см
    MW = n * cell
    FH = T_ + MW + Bm
    fig = plt.figure(figsize=(FW * CM, FH * CM))
    ax = axes_cm(fig, L, T_, MW, MW, FW, FH)
    im = ax.imshow(M, cmap=DIV, vmin=-1, vmax=1, interpolation='nearest')
    labs = [LAB.get(c, c) + ('$^{-}$' if sg[i] < 0 else '') for i, c in enumerate(order)]
    ax.set_yticks(range(n))
    ax.set_yticklabels(labs, fontsize=fs)
    ax.set_xticks(range(n))
    ax.set_xticklabels(labs, fontsize=fs, rotation=90)
    ax.tick_params(which='both', length=0, pad=1.5, top=False, right=False)
    D.no_minor(ax)
    gid = np.array(['окр.' if g.startswith('X') else g for g in Gp.group.values])
    starts = [0] + [i for i in range(1, n) if gid[i] != gid[i - 1]] + [n]
    for b in starts[1:-1]:
        ax.axhline(b - 0.5, color=INK, lw=0.8)
        ax.axvline(b - 0.5, color=INK, lw=0.8)
    for i, pp in enumerate(Gp.paradigm.values):
        ax.add_patch(Rectangle((n - 0.5 + 0.35, i - 0.5), 1.0, 1, color=PCOL[pp], clip_on=False, lw=0))
    for a0, a1 in zip(starts[:-1], starts[1:]):
        g = gid[a0]
        mid = (a0 + a1 - 1) / 2
        small = a1 - a0 < 3
        ax.text(
            mid,
            -0.8,
            g,
            ha='center',
            va='bottom',
            fontsize=D.FS_SMALL if not small else D.FS_DENSE,
            rotation=90 if small else 0,
        )
    xl = L + MW + 0.65
    cax = axes_cm(fig, xl, T_ + 0.2, 0.32, MW * 0.42, FW, FH)
    cb = fig.colorbar(im, cax=cax)
    cb.ax.tick_params(labelsize=D.FS_SMALL, length=2)
    cb.outline.set_linewidth(0.5)
    cb.ax.yaxis.set_major_formatter(D.fmt_comma())
    cb.set_label('ρ Спірмена (знак вирівняно)' if wide else 'ρ Спірмена\n(знак вирівняно)', fontsize=D.FS_SMALL)
    h = [
        Patch(color=PCOL[k], label=PNAME[k].replace(' ', '\n') if wide else PNAME[k])
        for k in PCOL
        if k in set(Gp.paradigm)
    ]
    fig.legend(
        handles=h,
        loc='upper left',
        bbox_to_anchor=((xl - 0.25) / FW, 1 - (T_ + MW * 0.6) / FH),
        handlelength=0.8 if wide else 1.0,
        handletextpad=0.4 if wide else None,
        borderpad=0.3 if wide else None,
        fontsize=D.FS_DENSE if wide else D.FS_SMALL,
        title='парадигма',
        title_fontsize=D.FS_DENSE if wide else D.FS_SMALL,
        alignment='left',
        borderaxespad=0,
    )
    D.save(fig, F / fname)


# ============================================================ портрети подій
def event_grid(a, eids, fname, part='2.2', groups_sel=None, with_x=True, legend=True):
    groups = [k for k in PARTG[part] if not k.startswith('X')]
    xk = [k for k in PARTG[part] if k.startswith('X')][0]
    if groups_sel is not None:
        groups = [g for g in groups if g in groups_sel]
    xm = MEM[xk] if with_x else []
    FW = D.FULL
    L = 3.3
    RGT = 1.1 if with_x else 0.25
    gap = 0.45
    nc = len(eids)
    cw = (FW - L - RGT - gap * (nc - 1)) / nc
    hp, hg, hx, vg = 1.45, 1.3, 0.36 * len(xm) + 0.1, 0.18
    TOP = 1.35
    BOT = 0.95 + (0.65 if legend else 0)
    rows = [('price', hp)] + [(g, hg) for g in groups] + ([(xk, hx)] if with_x else [])
    FH = TOP + sum(h for _, h in rows) + vg * (len(rows) - 1) + BOT
    fig = plt.figure(figsize=(FW * CM, FH * CM))
    for j, e in enumerate(eids):
        r = CAT[CAT.event_id == e].iloc[0]
        i = ev_index(a, e)
        T = int(r.i1 - r.i0)
        x = L + j * (cw + gap)
        pr = P[f'{a}|price|N'][i]
        y = TOP
        for ri, (k, h) in enumerate(rows):
            ax = axes_cm(fig, x, y, cw, h, FW, FH)
            last = ri == len(rows) - 1
            if k == 'price':
                ax.plot(ks, pr, color=INK, lw=1.0)
                mark(ax, T)
                y01(ax, j == 0)
                ax.set_title(
                    f'{e}\n{r.t0:%d.%m.%Y}\n{CLS[r.cls]}, −{r.drop_pct:.0f} %' + (' (Б)' if r.B else ''),
                    fontsize=D.FS_SMALL,
                    pad=3,
                    linespacing=1.05,
                )
                if j == 0:
                    rowlab(fig, L - 0.45, y + h / 2, ANAME[a], FW, FH)
            elif k.startswith('X'):
                M = np.stack([P[f'{a}|{c}|N'][i] for c in xm])
                im = ax.imshow(
                    M,
                    aspect='auto',
                    cmap=DIV,
                    vmin=0,
                    vmax=1,
                    extent=[ks[0] - 0.5, ks[-1] + 0.5, len(xm) - 0.5, -0.5],
                    interpolation='nearest',
                )
                ax.axvline(0, color=INK, lw=0.8)
                ax.axvline(-60, color=INK, lw=0.6, ls=(0, (2, 2)))
                ax.set_yticks(range(len(xm)))
                ax.set_yticklabels([LAB.get(c, c) for c in xm] if j == 0 else [], fontsize=D.FS_DENSE)
                ax.tick_params(axis='y', which='both', length=0, pad=1.5, right=False)
                ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
                if j == 0:
                    rowlab(fig, L - 1.4, y + h / 2, 'окремі\nпоказники', FW, FH)
            else:
                mem = MEM[k]
                ax.plot(ks, pr, color=D.C_BLUE, lw=0.7, alpha=0.6, ls=(0, (3, 1.5)))
                for c in mem:
                    ax.plot(ks, P[f'{a}|{c}|N'][i], color=GREY, lw=0.35, alpha=0.5)
                ax.plot(ks, P[f'{a}|{k}|N'][i], color=INK, lw=1.2)
                mark(ax, T)
                y01(ax, j == 0)
                if j == 0:
                    rowlab(
                        fig,
                        L - 0.45,
                        y + h / 2,
                        (GN[k][:-1] + f', {len(mem)})') if k == 'G7' else GN[k].replace('\n', f' ({len(mem)})\n', 1),
                        FW,
                        FH,
                    )
            xticks_days(ax, last)
            if last:
                ax.set_xlabel('дні від $t_0$')
            y += h + vg
    if with_x:
        hx_ = rows[-1][1]
        cax = axes_cm(fig, FW - RGT + 0.3, FH - BOT - hx_, 0.25, hx_, FW, FH)
        cb = fig.colorbar(im, cax=cax, ticks=[0, 0.5, 1])
        cb.ax.tick_params(labelsize=D.FS_DENSE, length=2)
        cb.outline.set_linewidth(0.5)
        cb.ax.yaxis.set_major_formatter(D.fmt_comma())
        cb.ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    if legend:
        h = [
            Line2D([], [], color=INK, lw=1.2, label='медіана групи'),
            Line2D([], [], color=GREY, lw=0.7, label='члени групи'),
            Line2D([], [], color=D.C_BLUE, lw=0.9, ls=(0, (3, 1.5)), label='ринок (нормоване закриття)'),
        ]
        fig.legend(
            handles=h,
            loc='lower center',
            ncol=3,
            bbox_to_anchor=(0.5 + (L - RGT) / 2 / FW, 0.0),
            columnspacing=1.2,
            borderaxespad=0.1,
        )
    D.save(fig, F / fname)


def composite(fname, part='2.2', groups_sel=None):
    groups = [k for k in PARTG[part] if not k.startswith('X')]
    if groups_sel is not None:
        groups = [g for g in groups if g in groups_sel]
    FW = D.FULL
    L = 3.25
    gap = 0.3
    nc = 3
    cw = (FW - L - 0.15 - gap * (nc - 1)) / nc
    hrow, vg, TOP, BOT = 1.5, 0.2, 0.95, 1.6
    rows = ['price'] + groups
    FH = TOP + len(rows) * hrow + (len(rows) - 1) * vg + BOT
    fig = plt.figure(figsize=(FW * CM, FH * CM))
    for j, a in enumerate(['SPX', 'BTC', 'BRENT']):
        x = L + j * (cw + gap)
        ns = {c: int((P[f'{a}_cls'] == c).sum()) for c in ['crash', 'critical']}
        for gi, k in enumerate(rows):
            ax = axes_cm(fig, x, TOP + gi * (hrow + vg), cw, hrow, FW, FH)
            for c, col in [('critical', C_CRIT), ('crash', C_CRASH)]:
                sel = P[f'{a}_cls'] == c
                X = P[f'{a}|{k}|N'][sel]
                lo, hi = boot_ci_median(X)
                ax.fill_between(ks, lo, hi, color=col, alpha=0.22, lw=0)
                ax.plot(ks, np.nanmedian(X, 0), color=col, lw=1.2)
            ax.axvline(0, color=INK, lw=0.8)
            ax.axvline(-60, color=GREY, lw=0.6, ls=(0, (2, 2)))
            y01(ax, j == 0)
            if j == 0:
                rowlab(fig, L - 0.45, TOP + gi * (hrow + vg) + hrow / 2, 'ринок' if k == 'price' else GN[k], FW, FH)
            xticks_days(ax, gi == len(rows) - 1)
            if gi == 0:
                ax.set_title(
                    f'{ANAME[a]}\nкрахи — {ns["crash"]}, критичні — {ns["critical"]}',
                    fontsize=D.FS_SMALL,
                    pad=3,
                    linespacing=1.05,
                )
            if gi == len(rows) - 1:
                ax.set_xlabel('дні від $t_0$')
    h = [
        Line2D([], [], color=C_CRASH, lw=1.2, label='крахи'),
        Line2D([], [], color=C_CRIT, lw=1.2, label='критичні події'),
        Patch(color='0.6', alpha=0.4, label='95 % бутстреп-інтервал медіани'),
    ]
    fig.legend(
        handles=h,
        loc='lower center',
        ncol=3,
        bbox_to_anchor=(0.5 + (L - 0.15) / 2 / FW, 0.0),
        columnspacing=1.2,
        borderaxespad=0.1,
    )
    D.save(fig, F / fname)


if want('2_6'):
    corr_heatmap('fig2_6.png', '2.2')
if want('2_13'):
    corr_heatmap('fig2_13.png', '2.3')
for a, nm in [('SPX', '7'), ('BTC', '8'), ('BRENT', '9')]:
    if want(f'2_{nm}'):
        event_grid(a, KEY[a], f'fig2_{nm}a.png', '2.2', groups_sel=['G1', 'G2', 'G3'], with_x=True, legend=False)
        event_grid(a, KEY[a], f'fig2_{nm}b.png', '2.2', groups_sel=['G4', 'G5', 'G6'], with_x=False, legend=True)
for a, nm in [('SPX', '16'), ('BTC', '17'), ('BRENT', '18')]:
    if want(f'2_{nm}'):
        event_grid(a, KEY[a], f'fig2_{nm}.png', '2.3')
if want('2_10'):
    composite('fig2_10a.png', '2.2', ['G1', 'G2', 'G3'])
    composite('fig2_10b.png', '2.2', ['G4', 'G5', 'G6'])
if want('2_19'):
    composite('fig2_19.png', '2.3')

# ============================================================ 2.11: середні спектри і ширина спектра
if want('2_11'):
    S = np.load(V / 'ch22_spectra.npz')
    lab = {
        'calm': ('спокійні точки відліку', '0.45'),
        'pre': ('перед подією (вікно до τ − 1)', D.C_BLUE),
        'post': ('після початку падіння (до τ + 19)', D.C_RED),
    }
    f, axs = D.subplots(1, 3, D.FULL, 6.3, sharey=True)
    for ax, a in zip(axs, ['SPX', 'BTC', 'BRENT']):
        for w, (t, c) in lab.items():
            ax.plot(
                S[f'{a}_{w}_alpha_mean'],
                S[f'{a}_{w}_f_mean'],
                'o-',
                ms=3,
                lw=1.0,
                color=c,
                label=t,
                mfc='white' if w == 'calm' else c,
            )
        ax.set_title(ANAME[a])
        ax.set_xlabel('α')
    axs[0].set_ylabel('середній f(α)')
    f.legend(
        *axs[0].get_legend_handles_labels(), loc='outside lower center', ncol=3, columnspacing=1.0, fontsize=D.FS_SMALL
    )
    D.save(f, F / 'fig2_11a.png')
    f, axs = D.subplots(1, 3, D.FULL, 4.0, sharey=True)
    for ax, a in zip(axs, ['SPX', 'BTC', 'BRENT']):
        bp = ax.boxplot(
            [S[f'{a}_{w}_dalpha'] for w in lab],
            orientation='horizontal',
            widths=0.55,
            whis=(5, 95),
            showfliers=False,
            patch_artist=True,
            medianprops=dict(color='black', lw=0.9),
        )
        for patch, (w, (t, c)) in zip(bp['boxes'], lab.items()):
            patch.set_facecolor(c)
            patch.set_alpha(0.5)
            patch.set_edgecolor(c)
        ax.set_yticks([1, 2, 3])
        ax.set_yticklabels(['спокійні', 'перед', 'після'])
        ax.set_xlabel('Δα')
        D.no_minor(ax, x=False)
        ax.set_title(ANAME[a])
        ax.tick_params(axis='y', which='both', right=False)
    D.save(f, F / 'fig2_11b.png')

# ============================================================ 2.12: ROC
if want('2_12'):
    roc = pd.read_csv(V / 'ch22_roc.csv')
    for g, suf in [('all', 'a'), ('endogenous', 'b')]:
        f, ax = D.subplots(1, 1, D.HALF, 7.6)
        sub = roc[(roc.group == g) & (roc.indicator != 'SigmaW')]
        for (nm, d), c in zip(sub.groupby('indicator', sort=False), [D.C_BLUE, D.C_RED, D.C_GREEN]):
            ax.step(
                d.fpr,
                d.tpr,
                where='post',
                color=c,
                lw=1.2,
                label=f'{LAB.get(nm, nm)} (AUC = {d.auc.iloc[0]:.2f})'.replace('.', ','),
            )
        ax.plot([0, 1], [0, 1], color='0.6', lw=0.7, ls='--')
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect('equal')
        ax.set_xlabel('FPR')
        ax.set_ylabel('TPR')
        ax.legend(loc='lower right', fontsize=D.FS_SMALL, handlelength=1.2, borderaxespad=0.2)
        D.save(f, F / f'fig2_12{suf}.png')

# ============================================================ 2.14, 2.15, 2.20 — дані з 72_ch23_windows.py
if want('2_14') or want('2_15') or want('2_20'):
    C3 = load('ch23', '72_ch23_windows.py')
    D.setup()

if want('2_14'):
    EVS = C3.EV13
    cmb = ListedColormap(['white', INK])
    # (а) фазові портрети 6 подій: 2 рядки × 3
    f, axs = D.subplots(2, 3, D.FULL, 10.2)
    for ax, eid in zip(axs.ravel(), EVS):
        r, a, i0 = C3.ev(eid)
        p = C3.SER[a].close.values
        w = C3.W[a]
        (b0, e0), (b1, e1) = C3.windows(a, i0)
        _, s = C3.recmat(p[b1:e1])
        dx = np.diff(s)
        x = s[:-1]
        n_pre = w - C3.H_R
        ax.plot(x[:n_pre], dx[:n_pre], color=D.C_BLUE, lw=0.45, alpha=0.7)
        ax.scatter(x[:n_pre], dx[:n_pre], s=2.5, color=D.C_BLUE, lw=0, alpha=0.85)
        ax.plot(x[n_pre - 1 :], dx[n_pre - 1 :], color=D.C_RED, lw=1.0, marker='o', ms=2.6, mew=0)
        ax.axhline(0, color=GREY, lw=0.5)
        ax.set_title(f'{ANAME[a]}, {r.t0:%m.%Y}', fontsize=D.FS_SMALL)
    for ax in axs[1]:
        ax.set_xlabel('$x_t$')
    for ax in axs[:, 0]:
        ax.set_ylabel(r'$x_{t+1}-x_t$')
    D.save(f, F / 'fig2_14a.png')
    rows = []
    for suf, a in [('b', 'SPX'), ('c', 'BTC'), ('d', 'BRENT')]:
        evs = [e for e in EVS if e.startswith(a + '-')]
        FW, FH = D.FULL, 5.9
        rw = 3.3
        L0 = 1.0
        gin = 0.3
        gout = 1.0
        fig = plt.figure(figsize=(FW * CM, FH * CM))
        for k, eid in enumerate(evs):
            r, a_, i0 = C3.ev(eid)
            p = C3.SER[a].close.values
            w = C3.W[a]
            (b0, e0), (b1, e1) = C3.windows(a, i0)
            x0 = L0 + k * (2 * rw + gin + gout)
            fig.text(
                (x0 + rw + gin / 2) / FW,
                1 - 0.05 / FH,
                f'{r.t0:%d.%m.%Y}: {CLS[r.cls]}, −{f1(r.drop_pct)} %',
                ha='center',
                va='top',
                fontsize=D.FS_SMALL,
            )
            for jj, (tag, (b, e), off) in enumerate([('pre', (b0, e0), -w), ('fall', (b1, e1), C3.H_R - w)]):
                M, _ = C3.recmat(p[b:e])
                ax = axes_cm(fig, x0 + jj * (rw + gin), 1.5, rw, rw, FW, FH)
                ax.imshow(
                    M,
                    cmap=cmb,
                    origin='lower',
                    extent=(off - 0.5, off + w - 0.5, off - 0.5, off + w - 0.5),
                    interpolation='nearest',
                    aspect='equal',
                )
                if tag == 'fall':
                    for z in (ax.axvline, ax.axhline):
                        z(-0.5, color=D.C_RED, lw=0.9)
                step = 100 if w == 250 else 50
                tk = np.arange(int(np.ceil(off / step)) * step, off + w, step)
                ax.set_xticks(tk)
                ax.set_yticks(tk)
                ax.tick_params(which='both', labelsize=D.FS_DENSE, length=2, pad=1.5, top=False, right=False)
                D.no_minor(ax)
                if jj == 1:
                    ax.tick_params(labelleft=False)
                v = dict(zip(C3.ind.RQA_NAMES, C3.ind.rqa(p[b:e])))
                rows.append(dict(event_id=eid, window=tag, **v))
                ax.set_title(
                    f'RR {f2(v["RR"])}; DET {f2(v["DET"])}\nL {f1(v["L"])}; LAM {f2(v["LAM"])}',
                    fontsize=D.FS_DENSE,
                    pad=2.5,
                    linespacing=1.05,
                )
                ax.set_xlabel('день від $t_0$', fontsize=D.FS_SMALL, labelpad=1)
        D.save(fig, F / f'fig2_14{suf}.png')
    chk = pd.read_csv(V / 'ch23_windows.csv')
    for rr in rows:
        c = chk[(chk.event_id == rr['event_id']) & (chk.window == rr['window'])].iloc[0]
        assert np.allclose([rr['RR'], rr['DET'], rr['L'], rr['LAM']], [c.RR, c.DET, c.L, c.LAM], equal_nan=True), rr[
            'event_id'
        ]
    print('2.14: значення RQA збігаються з ch23_windows.csv')

if want('2_15'):
    out = []
    for k, (eid, suf) in enumerate(zip(C3.EV14, 'ab')):
        r, a, i0 = C3.ev(eid)
        p = C3.SER[a].close.values
        w = C3.W[a]
        f = plt.figure(figsize=(D.FULL * CM, 6.6 * CM), layout='constrained')
        f.get_layout_engine().set(w_pad=0.02, h_pad=0.02, wspace=0.03)
        gs = f.add_gridspec(1, 3, width_ratios=[1, 1, 0.78])
        ccdf = {}
        for j, (tag, (b, e), ttl) in enumerate(
            [('pre', C3.windows(a, i0)[0], 'до події'), ('fall', C3.windows(a, i0)[1], 'з падінням')]
        ):
            y = np.array(p[b:e], dtype=float)
            Ed = C3.vg_edges(y)
            n = len(y)
            deg = np.bincount(Ed.ravel(), minlength=n)
            ln = Ed[:, 1] - Ed[:, 0]
            t = np.arange(b, e) - i0
            ax = f.add_subplot(gs[j])
            for u, v in Ed:
                ax.plot([t[u], t[v]], [y[u], y[v]], color=GREY, lw=0.2, alpha=0.45, zorder=1)
            ax.plot(t, y, color=INK, lw=0.8, zorder=2)
            if tag == 'fall':
                ax.plot(t[t >= 0], y[t >= 0], color=D.C_RED, lw=1.1, zorder=3)
            hub = np.argsort(deg)[-3:]
            ax.scatter(t[hub], y[hub], s=22, facecolor=D.C_RED, edgecolor='white', lw=0.5, zorder=4)
            ax.axvline(0, color=INK, lw=0.7, ls=(0, (2, 2)))
            ax.set_title(
                f'{ttl}: {nform(len(Ed))},\nсер. довжина {f1(ln.mean())} дн., ' + r'$k_{\max}$' + f' = {deg.max()}',
                fontsize=D.FS_SMALL,
                linespacing=1.05,
            )
            if j == 0:
                ax.set_ylabel(f'{ANAME[a]}, ' + ('дол. США' if a == 'BTC' else 'пункти'))
            ax.set_xlim(t[0] - 2, t[-1] + 2)
            ax.yaxis.set_major_formatter(THOUS)
            ax.set_xlabel('день від $t_0$')
            out.append(dict(event_id=eid, window=tag, n_edges=len(Ed), mean_len=ln.mean(), deg_max=int(deg.max())))
            xs = np.sort(ln)
            ccdf[tag] = (xs, 1 - np.arange(len(xs)) / len(xs))
        ax = f.add_subplot(gs[2])
        for tag, c, lab in [('pre', D.C_BLUE, 'до події'), ('fall', D.C_RED, 'з падінням')]:
            ax.step(*ccdf[tag], where='post', color=c, lw=1.1, label=lab)
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_ylabel(r'$P(\ell \geq x)$')
        ax.set_xlabel('довжина x, дні')
        ax.legend(loc='lower left', fontsize=D.FS_SMALL, handlelength=1.2)
        ax.set_title('довжини ребер', fontsize=D.FS_SMALL)
        D.save(f, F / f'fig2_15{suf}.png')
    chk = pd.read_csv(V / 'ch23_vg_windows.csv')
    for o in out:
        c = chk[(chk.event_id == o['event_id']) & (chk.window == o['window'])].iloc[0]
        assert c.n_edges == o['n_edges'] and c.deg_max == o['deg_max'] and abs(c.mean_len - o['mean_len']) < 1e-9
    print('2.15: числа збігаються з ch23_vg_windows.csv')

if want('2_20'):
    HEAD = [
        ('перед подією,\nокремі ринки', ['S&P 500 (45)', 'BTC-USD (29)', 'Brent (20)']),
        ('перед подією,\nтри ринки разом', ['крахи (33)', 'критичні (61)', 'ендогенні (11)', 'екзогенні (29)']),
        ('перед подією:\nознака бульбашки', ['з бульбашкою (19)', 'без бульбашки (75)']),
        ('реакція на подію', ['S&P 500 (45)', 'BTC-USD (29)', 'Brent (20)']),
    ]
    cols = C3.heat_data()
    chkA = pd.read_csv(V / 'ch23_heat_auc.csv', index_col=0)
    norm = TwoSlopeNorm(vcenter=0.5, vmin=0.15, vmax=0.85)
    for part, suf in [('2.2', 'a'), ('2.3', 'b')]:
        Gp = G[G.part == part]
        order = []
        for gk in dict.fromkeys(Gp.group):
            sub = Gp[Gp.group == gk]
            sub = (
                sub.sort_values(['sign', 'paradigm', 'indicator'], ascending=[False, True, True])
                if not gk.startswith('X')
                else sub
            )
            order += [(gk, c, pc) for c, pc in zip(sub.indicator, sub.paradigm)]
        names = [c for _, c, _ in order]
        A = np.array([[d.loc[c, 'auc'] for _, d in cols] for c in names]).T
        Pn = np.array([[d.loc[c, 'p_shift'] for _, d in cols] for c in names]).T
        Pb = np.array([[d.loc[c, 'p_bh'] for _, d in cols] for c in names]).T
        assert np.allclose(A, chkA.loc[names].values.T, equal_nan=True)
        nr, nc = A.shape  # рядки — 12 умов, стовпці — індикатори
        starts = [0, 3, 7, 9, 12]
        blk = np.searchsorted(starts[1:-1], np.arange(nr), side='right')
        ypos = np.arange(nr) + (blk + 1) * 1.0
        FW = D.FULL
        L = 3.15
        cw = (FW - L - 0.15) / nc
        rh = 0.44
        TOPc = 0.55
        HH = (ypos[-1] + 1) * rh
        BOTl = 2.35
        LEG = 0.95
        fsn = D.FS_DENSE if nc < 40 else 9
        FH = TOPc + HH + BOTl + LEG
        fig = plt.figure(figsize=(FW * CM, FH * CM))
        ax = axes_cm(fig, L, TOPc, nc * cw, HH, FW, FH)
        for i in range(nr):
            ax.imshow(
                A[[i], :],
                cmap=DIV,
                norm=norm,
                aspect='auto',
                extent=(-0.5, nc - 0.5, ypos[i] + 0.5, ypos[i] - 0.5),
                interpolation='nearest',
            )
        yy, xx = np.nonzero(Pb < 0.05)
        ax.scatter(xx, ypos[yy], s=13, marker='o', facecolor=INK, edgecolor='white', lw=0.3, zorder=3)
        yy, xx = np.nonzero((Pn < 0.05) & ~(Pb < 0.05))
        ax.scatter(xx, ypos[yy], s=10, marker='o', facecolor='none', edgecolor=INK, lw=0.6, zorder=3)
        ax.set_xlim(-0.5, nc - 0.5)
        ax.set_ylim(ypos[-1] + 0.5, ypos[0] - 1.5)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_yticks(ypos)
        ax.set_yticklabels([l for _, ls in HEAD for l in ls], fontsize=D.FS_SMALL)
        ax.set_xticks(range(nc))
        ax.set_xticklabels([LAB.get(c, c) for c in names], fontsize=fsn, rotation=90)
        ax.tick_params(which='both', length=0, pad=1.5, top=False, right=False)
        ax.tick_params(axis='x', pad=13)
        D.no_minor(ax)
        grp = [g for g, _, _ in order]
        for bnd in [i for i in range(1, nc) if grp[i] != grp[i - 1]]:
            ax.axvline(bnd - 0.5, color='white', lw=2.0)
        for gk in dict.fromkeys(grp):
            ii = [i for i, g in enumerate(grp) if g == gk]
            x0, x1 = ii[0] - 0.4, ii[-1] + 0.4
            ax.plot([x0, x1], [ypos[0] - 1.6, ypos[0] - 1.6], color=INK, lw=0.7, clip_on=False)
            ax.text(
                (x0 + x1) / 2,
                ypos[0] - 1.75,
                'окр.' if gk.startswith('X') else gk,
                ha='center',
                va='bottom',
                fontsize=D.FS_SMALL,
                fontweight='bold',
                clip_on=False,
            )
        for i, (_, c, pc) in enumerate(order):
            ax.add_patch(Rectangle((i - 0.5, ypos[-1] + 0.55), 1, 0.4, color=PCOL[pc], lw=0, clip_on=False))
        for b, (ttl, _) in enumerate(HEAD):
            ax.text(
                -0.5 - (L - 0.1) / cw,
                ypos[starts[b]] - 0.95,
                ttl.replace('\n', ' ') + ':',
                ha='left',
                va='center',
                fontsize=D.FS_SMALL,
                fontstyle='italic',
                clip_on=False,
            )
        # шкала і легенда внизу
        yl = TOPc + HH + BOTl + 0.15
        cax = axes_cm(fig, 1.1, yl, 3.4, 0.28, FW, FH)
        cb = fig.colorbar(
            matplotlib.cm.ScalarMappable(norm=norm, cmap=DIV), cax=cax, orientation='horizontal', ticks=[0.2, 0.5, 0.8]
        )
        cb.ax.tick_params(labelsize=D.FS_SMALL, length=2)
        cb.ax.xaxis.set_major_formatter(D.fmt_comma())
        cb.outline.set_linewidth(0.5)
        fig.text(0.95 / FW, 1 - (yl + 0.14) / FH, 'AUC', ha='right', va='center', fontsize=D.FS_SMALL)
        h = [
            Line2D([], [], marker='o', ls='', mfc=INK, mec='white', ms=4.5, label=r'$p_{\mathrm{БХ}}$ < 0,05'),
            Line2D([], [], marker='o', ls='', mfc='none', mec=INK, ms=4, label='p < 0,05 без поправки'),
        ] + [Patch(color=PCOL[k], label=PNAME[k]) for k in (['ENT', 'MF'] if part == '2.2' else ['RQA', 'NVG'])]
        fig.legend(
            handles=h,
            loc='center left',
            bbox_to_anchor=(4.85 / FW, 1 - (yl + 0.14) / FH),
            ncol=4,
            fontsize=D.FS_SMALL,
            handlelength=1.0,
            columnspacing=0.9,
            handletextpad=0.4,
            borderaxespad=0,
        )
        D.save(fig, F / f'fig2_20{suf}.png')
print('ok')
