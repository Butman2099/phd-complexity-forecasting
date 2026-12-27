"""Рисунки розділу 1 (рис. 1.1–1.7).

Рис. 1.2 (стилізовані факти: доходності, автокореляції, хвости розподілу) і 1.4 (ціни з кризовими епізодами) будуються
за рядами трьох ринків у тому самому складі, що й табл. 1.2 (функція load із 10_stylized_facts.py). Рис. 1.1, 1.3 і
1.5–1.7 — схеми, накреслені в сантиметрових координатах; даних вони не потребують. Номери джерел на рис. 1.1 відповідають
списку використаних джерел дисертації і зібрані в словнику REFS.

Вхід: ../chapter2/data/series_SPX.csv, series_BTC.csv, brent_eia_rbrte.csv (лише для рис. 1.2 і 1.4).
Вихід: fig/fig1_*.png.
Запуск: python scripts/80_figs_1.py [1_1,1_2,...]
"""

import importlib.util, sys
from pathlib import Path

import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from scipy import stats

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R.parent / 'common'))
import figstyle as D
from figstyle import INK, arrow, box, line, text

_spec = importlib.util.spec_from_file_location('stylized_facts', Path(__file__).with_name('10_stylized_facts.py'))
_facts = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_facts)

D.setup()
F = R / 'fig'
F.mkdir(exist_ok=True)
ONLY = sys.argv[1].split(',') if len(sys.argv) > 1 else None

# номери джерел на рис. 1.1 (список використаних джерел дисертації)
REFS = {
    'equilibrium': '[1–3]',
    'econometric': '[4–7]',
    'econophysical': '[8–11]',
    'complex': '[15, 18, 19]',
    'ml': '[13, 14, 16]',
    'hybrid': '[17]',
}


def want(k):
    """Чи замовлено рисунок k."""
    return ONLY is None or k in ONLY


A = [('S&P 500', 'SPX'), ('BTC-USD', 'BTC'), ('Brent', 'BRENT')]
if want('1_2') or want('1_4'):
    A = [(nm, k, _facts.load(k)) for nm, k in A]


# ---------------- Рис. 1.2: стилізовані факти, (а)–(в) — за ринками
def acf(z, L):
    z = z - z.mean()
    v = np.dot(z, z)
    return np.array([np.dot(z[:-k], z[k:]) / v for k in range(1, L + 1)])


if want('1_2'):
    for j, (nm, k, p) in enumerate(A):
        c = D.ASSET_COL[k]
        r = np.log(p).diff().dropna()
        f = D.fig(D.FULL, 6.3 if j == 0 else 5.6)
        gs = f.add_gridspec(1, 3, width_ratios=[1.45, 1, 1])
        ax = f.add_subplot(gs[0])
        ax.plot(r.index, r.values * 100, color=c, lw=0.4)
        ax.set_ylabel('$r$, %')
        ax.xaxis.set_major_locator(mdates.YearLocator({'SPX': 20, 'BTC': 4, 'BRENT': 10}[k]))
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
        ax.xaxis.set_minor_locator(mdates.YearLocator(5 if k == 'SPX' else (1 if k == 'BTC' else 2)))
        ax = f.add_subplot(gs[1])
        L = 250
        lags = np.arange(1, L + 1)
        b = 1.96 / np.sqrt(len(r))
        ax.axhspan(-b, b, color='0.85', zorder=0, lw=0)
        ax.plot(lags, acf(r.values, L), color=D.C_GRAY, lw=0.6, label='$r$')
        ax.plot(lags, acf(np.abs(r.values), L), color=c, lw=1.1, label='$|r|$')
        ax.set_xlabel('лаг τ, днів')
        ax.set_ylabel('ρ(τ)')
        ax.set_xlim(0, L)
        ax = f.add_subplot(gs[2])
        z = (r - r.mean()) / r.std()
        for sgn, mk, lab in [(-1, 'v', 'лівий хвіст'), (1, '^', 'правий хвіст')]:
            s = np.sort((sgn * z)[sgn * z > 0].values)[::-1]
            cc = np.arange(1, len(s) + 1) / len(z)
            idx = np.unique(np.logspace(0, np.log10(len(s)), 45).astype(int)) - 1
            ax.loglog(s[idx], cc[idx], mk, ms=3, mfc='none' if sgn > 0 else c, mec=c, mew=0.6, ls='none', label=lab)
        xx = np.logspace(-1, np.log10(25), 100)
        ax.loglog(xx, stats.norm.sf(xx), 'k--', lw=0.8, label='гауссівський')
        ax.loglog(
            xx[xx > 2], 0.5 * (xx[xx > 2] / 2) ** -3 * stats.norm.sf(2) * 2, 'k:', lw=0.9, label=r'$\propto x^{-3}$'
        )
        ax.set_ylim(1 / len(z) / 3, 3)
        ax.set_xlim(0.1, 40)
        ax.set_xlabel('$x$, ст. відх.')
        ax.set_ylabel('P($|z| > x$)')
        if j == 0:
            from matplotlib.lines import Line2D

            hh = [
                Line2D([], [], color=D.C_GRAY, lw=0.8, label='$r$'),
                Line2D([], [], color=INK, lw=1.3, label='$|r|$'),
                Line2D([], [], marker='v', ls='', color=INK, ms=4, label='лівий хвіст'),
                Line2D([], [], marker='^', ls='', mfc='none', color=INK, ms=4, label='правий хвіст'),
                Line2D([], [], color='k', ls='--', lw=0.8, label='гауссівський'),
                Line2D([], [], color='k', ls=':', lw=0.9, label=r'$\propto x^{-3}$'),
            ]
            f.legend(handles=hh, loc='outside upper center', ncol=6, columnspacing=1.0, handletextpad=0.4)
        D.save(f, F / f'fig1_2{"abc"[j]}.png')

# ---------------- Рис. 1.4: ціни в лог-шкалі з кризовими епізодами, (а)–(в)
EP = {
    'S&P 500': [
        ('1962-03-15', '1962-06-26', '1962'),
        ('1973-01-11', '1974-10-03', '1973–74'),
        ('1987-08-25', '1987-12-04', '1987'),
        ('2000-03-24', '2002-10-09', '2000–02'),
        ('2007-10-09', '2009-03-09', '2007–09'),
        ('2020-02-19', '2020-03-23', '2020'),
        ('2022-01-03', '2022-10-12', '2022'),
        ('2025-02-19', '2025-04-08', '2025'),
    ],
    'BTC-USD': [
        ('2014-09-17', '2015-01-14', '2014–15'),
        ('2017-12-16', '2018-12-15', '2018'),
        ('2020-02-13', '2020-03-12', '2020'),
        ('2021-04-14', '2021-07-20', '2021'),
        ('2021-11-08', '2022-11-21', '2022'),
        ('2025-10-06', '2026-06-30', '2025–26'),
    ],
    'Brent': [
        ('1990-10-10', '1991-02-21', '1990–91'),
        ('1997-10-01', '1998-12-10', '1997–98'),
        ('2001-09-10', '2001-11-15', '2001'),
        ('2008-07-03', '2008-12-26', '2008'),
        ('2014-06-19', '2016-01-20', '2014–16'),
        ('2020-01-06', '2020-04-21', '2020'),
        ('2022-03-08', '2022-12-09', '2022'),
        ('2026-02-27', '2026-06-30', '2026'),
    ],
}
UNIT = {'S&P 500': 'пункти', 'BTC-USD': 'дол. США', 'Brent': 'дол. США / бар.'}
if want('1_4'):
    for j, (nm, k, p) in enumerate(A):
        f, ax = D.subplots(1, 1, D.FULL, 5.0)
        ax.semilogy(p.index, p.values, color=D.ASSET_COL[k], lw=0.8)
        lo, hi = p.min() * 0.7, p.max() * (30 if k == 'SPX' else 10)
        for i, (a, b, lab) in enumerate(EP[nm]):
            a = pd.Timestamp(a)
            b = pd.Timestamp(b)
            ax.axvspan(a, b, color='0.85', zorder=0, lw=0)
            xc = a + (b - a) / 2
            ha = 'center'
            if (xc - p.index[0]).days < 500:
                xc, ha = a, 'left'
            if (p.index[-1] - xc).days < 400:
                xc, ha = b, 'right'
            ax.text(
                xc,
                p.max() * [1.3, 3.2, 8.0][i % 3 if k == 'SPX' else i % 2],
                lab,
                ha=ha,
                va='bottom',
                fontsize=D.FS_SMALL,
            )
        ax.set_ylim(lo, hi)
        ax.set_xlim(p.index[0], p.index[-1] + pd.Timedelta(days=30 if k == 'BTC' else 120))
        ax.set_ylabel(UNIT[nm])
        ax.xaxis.set_major_locator(mdates.YearLocator(10 if k != 'BTC' else 2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
        ax.xaxis.set_minor_locator(mdates.YearLocator(1 if k == 'BTC' else 2))
        D.save(f, F / f'fig1_4{"abc"[j]}.png')

# ---------------- Рис. 1.1: еволюція парадигм
if want('1_1'):
    W, H = D.FULL, 9.6
    f, ax = D.scheme(W, H)
    st = [
        (
            '1. Ймовірнісно-\nрівноважна (1900–1970-ті)',
            'випадкове блукання,\nнормальність доходностей,\nраціональні агенти',
            'Bachelier, Markowitz,\nFama ' + REFS['equilibrium'],
        ),
        (
            '2. Економетрична\n(1970-ті – 2000-ні)',
            'лінійні стохастичні моделі,\nумовна гетероскедастич-\nність, режими',
            'Box та ін., Engle,\nBollerslev, Hamilton ' + REFS['econometric'],
        ),
        (
            '3. Фрактальна та\nеконофізична (з 1963)',
            'важкі хвости, скейлінг,\nдовга пам\'ять,\nмультифрактальність',
            'Mandelbrot, Peters,\nMantegna і Stanley ' + REFS['econophysical'],
        ),
        (
            '4. Складні адаптивні\nсистеми (з 1990-х)',
            'гетерогенні агенти,\nкритичність, сигнали\nраннього попередження',
            'Lux і Marchesi, Johansen\nта ін., Scheffer та ін. ' + REFS['complex'],
        ),
        (
            '5. Машинне та глибоке\nнавчання (з 1988)',
            'нелінійна апроксимація\nбез явної структурної\nмоделі',
            'White, Fischer і Krauss,\nGu та ін. ' + REFS['ml'],
        ),
        (
            '6. Гібридна складнісно-\nінформована (2020-ті)',
            'індикатори складності як\nознаки моделей ML / DL;\nмоніторинг + прогноз',
            'Raubitzek і Neubauer ' + REFS['hybrid'] + ';\nпідхід дисертації',
        ),
    ]
    gw = 0.55
    bw = (W - 2 * gw - 0.1) / 3
    bh = 4.35
    xs = [0.05, 0.05 + bw + gw, 0.05 + 2 * (bw + gw)]
    ys = [0.1, H - bh - 0.1]
    pos = [(xs[0], ys[0]), (xs[1], ys[0]), (xs[2], ys[0]), (xs[2], ys[1]), (xs[1], ys[1]), (xs[0], ys[1])]
    for k, ((t, idea, refs), (x, y)) in enumerate(zip(st, pos)):
        last = k == 5
        box(ax, x, y, bw, bh, fc='white' if last else '0.96', lw=1.3 if last else 0.7, ls='--' if last else '-')
        text(ax, x + bw / 2, y + 0.12, t, fs=11, fontweight='bold', va='top', linespacing=1.1)
        line(ax, [x + 0.2, x + bw - 0.2], [y + 1.62] * 2, color='0.6', lw=0.5, z=4)
        text(ax, x + bw / 2, y + 2.47, idea, fs=11, linespacing=1.1)
        text(ax, x + bw / 2, y + bh - 0.12, refs, fs=10, fontstyle='italic', va='bottom', linespacing=1.1)
    yc0, yc1 = ys[0] + bh / 2, ys[1] + bh / 2
    arrow(ax, xs[0] + bw, yc0, xs[1], yc0)
    arrow(ax, xs[1] + bw, yc0, xs[2], yc0)
    arrow(ax, xs[2] + bw / 2, ys[0] + bh, xs[2] + bw / 2, ys[1])
    arrow(ax, xs[2], yc1, xs[1] + bw, yc1)
    arrow(ax, xs[1], yc1, xs[0] + bw, yc1)
    D.save(f, F / 'fig1_1.png')

# ---------------- Рис. 1.3: властивості складної адаптивної системи -> парадигми вимірювання
if want('1_3'):
    W, H = D.FULL, 10.6
    f, ax = D.scheme(W, H)
    props = [
        'Нелінійність і зворотні зв’язки',
        'Гетерогенність і адаптивність агентів',
        'Емерджентність і самоорганізація',
        'Критичність, фазові переходи',
        'Мультимасштабність, важкі хвости',
        'Довготривала пам’ять',
        'Незворотність у часі',
        'Мінлива структура зв’язків',
    ]
    par = [
        ('Інформаційно-ентропійна\n(регулярність, непередбачуваність)\n20 мір', [0, 1, 2, 3, 6]),
        ('Мультифрактальна\n(спектр сингулярностей, скейлінг)\n17 показників', [3, 4, 5]),
        ('Рекурентна\n(повторюваність станів, детермінізм)\n15 мір', [0, 2, 3, 5]),
        ('Мережева: природний граф\nвидимості (топологія, спектр)\n26 мір', [2, 4, 6, 7]),
    ]
    lx, lw_, rx, rw = 0.05, 6.6, 9.85, 6.6
    text(ax, lx + lw_ / 2, 0.55, 'Властивості складної\nадаптивної системи', fs=12, fontweight='bold', linespacing=1.05)
    text(ax, rx + rw / 2, 0.55, 'Парадигми вимірювання\nскладності', fs=12, fontweight='bold', linespacing=1.05)
    top = 1.35
    ph = 0.78
    pg = 0.37
    py = [top + i * (ph + pg) for i in range(8)]
    for i, t in enumerate(props):
        box(ax, lx, py[i], lw_, ph, t, fc='0.93')
    span = py[-1] + ph - top
    qh = 1.75
    qg = (span - 4 * qh) / 3
    qy = [top + j * (qh + qg) for j in range(4)]
    for j, (t, lst) in enumerate(par):
        box(ax, rx, qy[j], rw, qh, t, lw=1.0, ls_text=1.1)
        for i in lst:
            arrow(ax, lx + lw_, py[i] + ph / 2, rx, qy[j] + qh / 2, lw=0.5, style='-', color='0.45')
    D.save(f, F / 'fig1_3.png')

# ---------------- Рис. 1.5: типологія подій
if want('1_5'):
    W, H = D.FULL, 9.9
    f, ax = D.scheme(W, H)
    cols = [
        'Ендогенна\n(після спекулятивної\nбульбашки)',
        'Екзогенна\n(після датованого\nзовнішнього шоку)',
        'Змішана\n(бульбашка +\nзовнішній тригер)',
    ]
    rowsT = [
        'КРАХ\n' + r'$z \geq z_c,\ T \leq T_c$' + ',\nхоча б один\nдень ≤ −3σ',
        'КРИТИЧНА\nПОДІЯ\n' + r'$z_k \leq z < z_c$' + '\nабо ' + r'$z \geq z_c$' + '\nза ' + r'$T > T_c$',
    ]
    cells = [
        [
            "S&P 500: жовтень 1987\nBTC-USD: грудень\n2017 – 2018\nBrent: липень –\nгрудень 2008",
            "BTC-USD: 12.03.2020\nBrent: березень –\nквітень 2020\nBrent: 2026\n(Ормузька протока)",
            "S&P 500:\nлютий – березень 2020\n(бульбашка + COVID-19);\nвересень – листопад 2008\n(бульбашка нерухомості\n+ банкрутство\nLehman Brothers)",
        ],
        [
            "S&P 500: 2000–2002\n(тривале падіння після\nбульбашки доткомів)",
            "Brent: 2014–2016\n(шок пропозиції)",
            "BTC-USD: листопад\n2021 – листопад 2022\n(після бульбашки\n2021 р.; крах\nTerra, FTX)",
        ],
    ]
    x0 = 0.6
    cx = x0 + 2.75
    cw = (W - 0.05 - cx) / 3
    hy = 0.75
    hh = 1.5
    rh = 3.6
    text(ax, cx + 1.5 * cw, 0.33, 'Ознака 2. Походження', fs=12, fontweight='bold')
    text(ax, 0.25, hy + hh + 0.12 + rh + 0.06, 'Ознака 1. Інтенсивність', fs=12, fontweight='bold', rotation=90)
    for j, c in enumerate(cols):
        box(ax, cx + j * cw + 0.05, hy, cw - 0.1, hh, c, fc='0.88', ls_text=1.1)
    for i, r_ in enumerate(rowsT):
        y = hy + hh + 0.12 + i * (rh + 0.12)
        box(ax, x0, y, cx - x0 - 0.1, rh, r_, fc='0.88', ls_text=1.15)
        for j in range(3):
            box(ax, cx + j * cw + 0.05, y, cw - 0.1, rh, cells[i][j], ls='--' if j == 2 else '-', ls_text=1.12, fs=10)
    D.save(f, F / 'fig1_5.png')

# ---------------- Рис. 1.6: таксономія методів прогнозування
if want('1_6'):
    W, H = D.FULL, 10.9
    f, ax = D.scheme(W, H)
    box(ax, 3.4, 0.05, W - 6.8, 0.75, 'Методи прогнозування фінансових часових рядів', fc='0.85', bold=True, fs=12)
    cw = 5.15
    gx = (W - 3 * cw - 0.1) / 2
    xs = [0.05 + i * (cw + gx) for i in range(3)]
    L1 = ['Статистичні та\nеконометричні', 'Класичне машинне\nнавчання', 'Глибоке навчання']
    for t, x in zip(L1, xs):
        box(ax, x, 1.35, cw, 1.0, t, fc='0.93', bold=True, fs=11, ls_text=1.05)
        arrow(ax, W / 2, 0.8, x + cw / 2, 1.35)
    stat = [
        'експоненційне згладжування',
        'спектральний і вейвлет-\nаналіз',
        'ARIMA, ARFIMA',
        'GARCH***, EGARCH, GJR;\nHAR***',
        'моделі з перемиканням\nрежимів',
    ]
    ml = [
        'лінійні з регуляризацією:\nлогістична L2*, Lasso*,\nгребенева*, SGD*',
        'метричні: k найближчих\nсусідів*',
        'ансамблі дерев: випадковий\nліс*, градієнтний бустинг*',
        'ядрові та байєсові: SVM,\nгауссівський процес*',
    ]
    dl = [
        'рекурентні: RNN**, LSTM,\nGRU**',
        'згорткові: FCN**, ResNet**,\nInceptionTime**',
        'гібридні рекурентно-\nзгорткові: LSTM-FCN*,\nGRU-FCN*, CNTC',
        'з механізмом уваги:\nMACNN*, TapNet*,\nтрансформери',
    ]

    def col(items, x, h, g=0.2):
        y = 2.75
        for t in items:
            hh = h * (t.count('\n') + 1) + 0.25
            used = '*' in t
            box(ax, x + 0.3, y, cw - 0.3, hh, t, lw=1.1 if used else 0.6, fs=10.5, ls_text=1.08)
            line(ax, [x + 0.12, x + 0.12], [2.35, y + hh / 2], color='0.5', lw=0.5)
            line(ax, [x + 0.12, x + 0.3], [y + hh / 2] * 2, color='0.5', lw=0.5)
            y += hh + g

    col(stat, xs[0], 0.42, 0.42)
    col(ml, xs[1], 0.42, 0.34)
    col(dl, xs[2], 0.42, 0.25)
    D.save(f, F / 'fig1_6.png')

# ---------------- Рис. 1.7: концептуальна схема
if want('1_7'):
    W, H = D.FULL, 14.15
    f, ax = D.scheme(W, H)
    cw = 7.85
    xl, xr = 0.05, W - 0.05 - cw
    cl, cr = xl + cw / 2, xr + cw / 2
    box(
        ax,
        xl,
        0.05,
        W - 0.1,
        0.8,
        'Дані: S&P 500 (з 1950 р.), BTC-USD (з 2010 р.), Brent (з 1987 р.) — підрозд. 2.1',
        fc='0.88',
        bold=True,
        fs=11,
    )
    box(ax, xl, 1.25, cw, 1.15, 'Каталог крахових і критичних подій:\nінтенсивність × походження — підрозд. 2.1')
    box(ax, xr, 1.25, cw, 1.15, 'Ковзне вікно W = 250 / 100 днів, крок 1;\nперетворення ряду у вікні — підрозд. 2.1')
    arrow(ax, cl, 0.85, cl, 1.25)
    arrow(ax, cr, 0.85, cr, 1.25)
    box(
        ax,
        xl,
        2.8,
        W - 0.1,
        1.15,
        'Індикатори складності чотирьох парадигм (78 на актив): ентропійні (20),\nмультифрактальні (17), рекурентні (15), природного графа видимості (26) — підрозд. 2.1',
        fc='0.95',
        lw=1.1,
    )
    arrow(ax, cl, 2.4, cl, 2.8)
    arrow(ax, cr, 2.4, cr, 2.8)
    text(
        ax,
        cl,
        4.42,
        'Гілка А. Моніторинг\n(розділ 2)',
        fs=11,
        fontweight='bold',
        linespacing=1.0,
        bbox=dict(fc='white', ec='none', pad=0.5),
        zorder=3,
    )
    text(
        ax,
        cr,
        4.42,
        'Гілка Б. Прогнозування тренду\nта волатильності (розділ 3)',
        fs=11,
        fontweight='bold',
        linespacing=1.0,
        bbox=dict(fc='white', ec='none', pad=0.5),
        zorder=3,
    )
    Ab = [
        'Динаміка індикаторів у передкризових\nі кризових вікнах — підрозд. 2.2, 2.3',
        'Валідація передвісників: ROC-AUC, тест\nциклічного зсуву, час випередження,\nпоправка FDR / Холма — підрозд. 2.1–2.3',
        'Узагальнення чотирьох парадигм: передвісник\nчи реакція; ендогенні / екзогенні\nподії — підрозд. 2.3',
        'Індикатори стану ринку: режим бульбашки\nі реакція на падіння — ознаки для розділу 3',
    ]
    Bb = [
        'Ознаки: індикатори складності + технічні +\nекзогенні; стандартизація за навчальною\nчастиною — підрозд. 3.1',
        'Дві задачі, h = 5–63 дні: напрям (фіксований\nгоризонт, потрійний бар\'єр, сканування\nтренду) і ln RV — підрозд. 3.1',
        'Класичне ML, гібридні й еталонні мережі DL;\nбази HAR, GARCH; покрокова валідація (буфер\n301 день), тест, щорічне перенавчання — 3.1',
        'Оцінювання: статистичні та економічні\nкритерії, абляція груп ознак — підрозд. 3.2, 3.3',
    ]
    y0 = 5.05
    bh = 1.55
    gy = 0.38
    for lst, x in [(Ab, xl), (Bb, xr)]:
        for k, t in enumerate(lst):
            y = y0 + k * (bh + gy)
            box(ax, x, y, cw, bh, t, lw=1.1 if k == 3 else 0.7, ls_text=1.12, fs=10.25)
            if k > 0:
                arrow(ax, x + cw / 2, y - gy, x + cw / 2, y)
        arrow(ax, x + cw / 2, 3.95, x + cw / 2, y0)
    ylast = y0 + 3 * (bh + gy)
    arrow(ax, xl + cw, ylast + bh / 2, xr, y0 + bh / 2, ls='--', lw=0.8)
    xm, ym = (xl + cw + xr) / 2, (ylast + bh / 2 + y0 + bh / 2) / 2
    ang = np.degrees(np.arctan2(-(y0 - ylast), xr - xl - cw))
    ax.text(
        xm,
        ym,
        'властивості індикаторів',
        fontsize=10,
        rotation=ang,
        rotation_mode='anchor',
        ha='center',
        va='center',
        bbox=dict(fc='white', ec='none', pad=0.5),
        color=INK,
        zorder=4,
    )
    yb = ylast + bh + 0.42
    box(
        ax,
        xl,
        yb,
        W - 0.1,
        H - yb - 0.05,
        'Складнісно-інформована система моніторингу криз і прогнозування тренду\nта волатильності: стан ринку + напрям тренду + прогноз ризику',
        fc='0.88',
        bold=True,
        fs=11,
    )
    arrow(ax, cl, ylast + bh, cl, yb)
    arrow(ax, cr, ylast + bh, cr, yb)
    D.save(f, F / 'fig1_7.png')
