"""Рисунки 3.1–3.4 підрозділу 3.1.

  3.1 (а, б) — схема обчислювального експерименту (дані, ознаки, цілі; моделі, валідація, оцінювання);
  3.2 (а–в)  — цілі двох задач на прикладі S&P 500: побудова міток напряму, мітки трьох методів, ln RV для п'яти
               горизонтів;
  3.3 (а–г)  — архітектури гібридних мереж LSTM-FCN, GRU-FCN, MACNN, TapNet і вихідний шар для двох задач;
  3.4 (а–в)  — єдина схема валідації для трьох активів.
Кожна частина — окремий файл fig/fig3_N{a,b,...}.png. Стиль — common/figstyle.py.
Вхід: analysis/u3/ch31_numbers.json (53_ch31_numbers.py), labels/u3 (uni/u10_labels.py), data/ohlc_*.parquet,
folds/test_events.csv (40_folds.py).
Запуск: python scripts/80_figs_31.py [3_1,3_2,3_3,3_4]   (без аргументу — усі рисунки)
"""

import os, sys, json

R = os.environ.setdefault("R3_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(R)
COMMON = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "common")
sys.path[:0] = [os.path.join(R, "scripts", p) for p in ("uni", "exp", "vol", "exp_d")] + [
    COMMON,
    os.path.join(R, "scripts"),
]
import numpy as np, pandas as pd
import figstyle as D
from figstyle import box, wbox, arrow, line, text, INK
import matplotlib, matplotlib.pyplot as plt, matplotlib.dates as mdates, matplotlib.ticker as mt
from matplotlib.patches import Rectangle, Patch
from matplotlib.lines import Line2D

D.setup()
ONLY = sys.argv[1].split(',') if len(sys.argv) > 1 else None


def want(k):
    return ONLY is None or k in ONLY


A = ["SPX", "BTC", "BRENT"]
AN = {"SPX": "S&P 500", "BTC": "BTC-USD", "BRENT": "Brent"}
GREY, LGREY = '#8f8f8f', '#d9d8d3'
THOUS = mt.FuncFormatter(lambda x, _: f'{x:,.0f}'.replace(',', ' ').replace('-', '−'))
fmt = lambda x: f"{x:g}".replace('.', ',')

# ================= рис. 3.1 (а, б)
if want('3_1'):
    N = json.load(open("analysis/u3/ch31_numbers.json"))
    th = lambda v: f"{v:,}".replace(',', '\u00a0')
    n = {a: N["parts"][a]["n"] for a in A}
    W = D.FULL
    SL = 0.55
    g = 0.25
    w3 = (W - SL - 2 * g) / 3
    X = [SL + i * (w3 + g) for i in range(3)]
    FS_ = 10

    def side(ax, y0, y1, t):
        ax.text(
            SL / 2 - 0.05, (y0 + y1) / 2, t, rotation=90, ha='center', va='center', fontsize=D.FS_SMALL, color='0.35'
        )

    def row3(ax, y, h, items, fc='white'):
        for x, (tt, body) in zip(X, items):
            wbox(ax, x, y, w3, h, body, fs=FS_, title=tt, fc=fc)

    def arrows3(ax, y0, y1):
        for x in X:
            arrow(ax, x + w3 / 2, y0, x + w3 / 2, y1)

    # (а): дані, ознаки, обробка, цілі
    hs = [2.75, 2.55, 1.35, 3.1]
    gy = 0.45
    H = sum(hs) + gy * 3 + 0.1
    f, ax = D.scheme(W, H)
    y = 0.05
    row3(
        ax,
        y,
        hs[0],
        [
            (
                "Дані",
                f"S&P\u00a0500: 1990–2026, {th(n['SPX'])}\u00a0дн.\nBTC-USD: 2014–2026, {th(n['BTC'])}\u00a0дн.\nBrent: 1990–2026, {th(n['BRENT'])}\u00a0дн.\n(OHLC; Brent — закриття)",
            ),
            (
                "Екзогенні ряди",
                "VIX, індекс долара, доходності облігацій США 10 років і 13 тижнів; ціни двох інших активів",
            ),
            (
                "Індикатори складності",
                "20 ентропійних, 17 мультифрактальних, 15 рекурентних, 26 мір графа видимості; W = 250 / 100",
            ),
        ],
    )
    side(ax, y, y + hs[0], 'дані')
    arrows3(ax, y + hs[0], y + hs[0] + gy)
    y += hs[0] + gy
    row3(
        ax,
        y,
        hs[1],
        [
            (
                "T — технічні ознаки (35)",
                "з ціни закриття: доходності, моментум, тренд, волатильність, статистичні, ризик, рівень ціни",
            ),
            (
                "E — екзогенні ознаки (11\u00a0/\u00a016\u00a0/\u00a012)",
                "рівні й зміни VIX, долара, доходностей, строковий спред; кореляція, бета",
            ),
            ("C — індикатори складності (78)", "чотири групи; ознаки стану ринку, а не автономні сигнали"),
        ],
        fc='0.97',
    )
    side(ax, y, y + hs[1], 'ознаки')
    arrows3(ax, y + hs[1], y + hs[1] + gy)
    y += hs[1] + gy
    wbox(
        ax,
        SL,
        y,
        W - SL,
        hs[2],
        "z-оцінка за навчальною частиною (обрізання ±10), без перетворення рівнів; глибина історії ознак — до W = 272 днів; набори: T + E (база), T + E + C (основний); абляція — T + E + група, T + E + C без групи",
        fs=FS_,
        fc='0.93',
    )
    side(ax, y, y + hs[2], 'обробка')
    arrows3(ax, y + hs[2], y + hs[2] + gy)
    y += hs[2] + gy
    row3(
        ax,
        y,
        hs[3],
        [
            (
                "Напрям: бінарна класифікація",
                "фіксований горизонт, потрійний бар'єр ±k·ATR, сканування тренду; правило 25\u00a0% нейтральних, які відкидаються",
            ),
            (
                "Горизонти прогнозу",
                "h = 5, 14 (основний), 21, 42, 63 дні; прямий прогноз; S&P 500 і Brent — торгові дні, BTC-USD — календарні",
            ),
            (
                "Волатильність: регресія",
                "y\u00a0=\u00a0ln\u00a0RV наступних h днів; прогноз дисперсії exp(ŷ\u00a0+\u00a0s²/2); оцінка Паркінсона (BTC-USD)",
            ),
        ],
    )
    side(ax, y, y + hs[3], 'цілі')
    D.save(f, "fig/fig3_1a.png")
    # (б): моделі, валідація, оцінювання
    hs = [2.95, 1.75, 1.75]
    H = sum(hs) + gy * 2 + 0.1
    f, ax = D.scheme(W, H)
    y = 0.05
    row3(
        ax,
        y,
        hs[0],
        [
            (
                "Класичні моделі (7)",
                "логістична / Lasso, гребенева, SGD, k-NN, випадковий ліс, гауссівський процес, бустинг; вхід — вектор $x_t$",
            ),
            (
                "Глибинні моделі (4 + 5)",
                "гібридні: LSTM-FCN, GRU-FCN, MACNN, TapNet; еталонні: FCN, ResNet, InceptionTime, RNN, GRU; вхід 30 днів × p",
            ),
            (
                "Бази порівняння",
                "напрям: більший клас, знак моментуму, «завжди +1», моделі на T\u00a0+\u00a0E; волатильність: HAR, HAR\u00a0+\u00a0VIX, GARCH(1,\u00a01)-t, NAIVE, MEAN",
            ),
        ],
        fc='0.97',
    )
    side(ax, y, y + hs[0], 'моделі')
    arrows3(ax, y + hs[0], y + hs[0] + gy)
    y += hs[0] + gy
    wbox(
        ax,
        SL,
        y,
        W - SL,
        hs[1],
        "Єдина схема валідації: тест — останні 20 % (з 05.2019 / 04.2024 / 05.2019); 5 валідаційних відрізків (250 / 183 / 250 днів) з розширюваним навчальним вікном; буфер B = 272 + 30 − 1 = 301 день; вибір конфігурації лише на валідації (ROC-AUC / QLIKE); на тесті — щорічне перенавчання (7 / 2 / 7 блоків) і статична модель; протокол зафіксовано до обчислення тесту",
        fs=FS_,
        fc='0.93',
    )
    side(ax, y, y + hs[1], 'валідація')
    arrows3(ax, y + hs[1], y + hs[1] + gy)
    y += hs[1] + gy
    wbox(
        ax,
        SL,
        y,
        W - SL,
        hs[2],
        "Оцінювання на тесті: ROC-AUC, MCC, збалансована точність, log-loss; QLIKE, MSE, регресія Мінсера–Зарновіца; DM (лаг h − 1, HLN), бутстреп-ДІ, MCS, ранги Фрідмана–Немені, критерій Пейджа; БХ / Холм і правило більшості; гіпотези H6–H13; економіка: стратегія за напрямом, управління волатильністю, DSR, PBO",
        fs=FS_,
        fc='0.97',
    )
    side(ax, y, y + hs[2], 'оцінка')
    D.save(f, "fig/fig3_1b.png")

# ================= рис. 3.2 (а–в)
if want('3_2'):
    import targets as T

    CAL = pd.read_csv("labels/u3/calibration_u.csv")
    lab = pd.read_parquet("labels/u3/SPX_labels_u.parquet")
    lab["date"] = pd.to_datetime(lab["date"])
    dd = pd.DatetimeIndex(lab.date)
    C = lab.close.values
    ATR = lab.atr.values
    cr = CAL[(CAL.asset == "SPX") & (CAL.h == 14)].iloc[0]
    s0, s1 = pd.Timestamp("2019-09-02"), pd.Timestamp("2020-05-29")
    m = (lab.date >= s0) & (lab.date <= s1)
    Fd = lab[m].reset_index(drop=True)
    xloc = mdates.MonthLocator()
    xfmt = mdates.DateFormatter('%m.%y')
    f, ax = D.subplots(1, 1, D.FULL, 7.6)
    ax.plot(Fd.date, Fd.close, color=INK, lw=1.0, zorder=3)
    for t, nm in [(pd.Timestamp("2019-10-21"), "А"), (pd.Timestamp("2020-02-14"), "Б")]:
        i = dd.get_loc(t)
        C0 = C[i]
        A0 = ATR[i]
        te = dd[i + 14]
        up, dn = C0 + cr.k * A0, C0 - cr.k * A0
        ax.add_patch(
            Rectangle(
                (mdates.date2num(t), dn),
                mdates.date2num(te) - mdates.date2num(t),
                up - dn,
                fc=LGREY,
                ec='none',
                alpha=0.6,
                zorder=1,
            )
        )
        ax.hlines([up, dn], t, te, color=GREY, lw=0.9, zorder=2)
        ax.vlines(te, dn, up, color=GREY, lw=0.9, ls=(0, (2, 1.5)), zorder=2)
        band = cr.c * np.sqrt(14) * A0
        ax.plot([te, te], [C0 - band, C0 + band], color=D.C_GREEN, lw=2.6, solid_capstyle='butt', zorder=4)
        ax.plot([t], [C0], 'o', ms=4.5, color=INK, zorder=5)
        best = (0, (0, 0), 5)
        for w in range(5, 16):
            y = C[i : i + w]
            x = np.arange(w)
            b, a0 = np.polyfit(x, y, 1)
            res = y - (a0 + b * x)
            se = np.sqrt((res**2).sum() / (w - 2) / ((x - x.mean()) ** 2).sum())
            tv = b / se
            if abs(tv) > abs(best[0]):
                best = (tv, (a0, b), w)
        tv, (a0, b), w = best
        xx = np.arange(w)
        ax.plot(dd[i : i + w], a0 + b * xx, color=D.C_ORANGE, lw=2.0, zorder=4)
        ax.annotate(
            f"{nm}: t = {tv:.1f}".replace('.', ',').replace('-', '−'),
            xy=(dd[i + w - 1], a0 + b * (w - 1)),
            xytext=(14, 12 if b > 0 else -22),
            textcoords='offset points',
            fontsize=D.FS_SMALL,
            color=INK,
            bbox=dict(fc='white', ec='none', pad=0.6),
            arrowprops=dict(arrowstyle='-', lw=0.5, color='0.4'),
        )
        ax.text(t, up, f" {nm}", fontsize=D.FS, va='bottom', ha='left', fontweight='bold')
    ax.set_xlim(s0, s1)
    ax.yaxis.set_major_formatter(THOUS)
    ax.set_ylabel('S&P 500, пункти')
    ax.xaxis.set_major_locator(xloc)
    ax.xaxis.set_major_formatter(xfmt)
    ax.legend(
        handles=[
            Patch(
                fc=LGREY, ec=GREY, lw=0.8, label=f"потрійний бар'єр: C ± {fmt(cr.k)}·ATR, вертикальний — через 14 днів"
            ),
            Line2D(
                [], [], color=D.C_GREEN, lw=2.6, label=f"нейтральна зона фіксованого горизонту: ±{fmt(cr.c)}·√14·ATR"
            ),
            Line2D(
                [], [], color=D.C_ORANGE, lw=2.0, label=f"найкраще вікно сканування тренду (поріг |t| = {fmt(cr.t)})"
            ),
        ],
        loc='lower left',
        fontsize=D.FS_SMALL,
    )
    lo_, hi_ = ax.get_ylim()
    ax.set_ylim(lo_ - 0.35 * (hi_ - lo_), hi_)
    D.save(f, "fig/fig3_2a.png")
    # (б) мітки за днями
    FW, FH = D.FULL, 4.3
    f = plt.figure(figsize=(FW * D.CM, FH * D.CM))
    L = 3.6
    cmap = {1.0: D.C_BLUE, -1.0: D.C_RED, 0.0: LGREY}
    x = mdates.date2num(Fd.date.values)
    wdt = np.r_[np.diff(x), 1]
    for k, (col, nm) in enumerate(
        [("FH_14", "фіксований горизонт"), ("TB_14", "потрійний бар'єр"), ("TS_14", "сканування тренду")]
    ):
        a2 = f.add_axes([L / FW, 1 - (0.1 + (k + 1) * 0.72 + k * 0.12) / FH, (FW - L - 0.15) / FW, 0.72 / FH])
        a2.bar(x, np.ones(len(x)), width=wdt, align='edge', color=[cmap[v] for v in Fd[col].values], lw=0)
        drop = (Fd[col] == 0).mean()
        a2.set_xlim(mdates.date2num(s0), mdates.date2num(s1))
        a2.set_yticks([])
        a2.set_ylim(0, 1)
        D.plain(a2)
        f.text(
            (L - 0.15) / FW,
            1 - (0.1 + (k + 0.5) * 0.72 + k * 0.12) / FH,
            f"{nm}\n(відкинуто {100 * drop:.0f} %)",
            ha='right',
            va='center',
            fontsize=D.FS_SMALL,
            linespacing=1.0,
        )
        for sp in ('top', 'right', 'left'):
            a2.spines[sp].set_visible(False)
        if k < 2:
            a2.tick_params(labelbottom=False, bottom=False)
        else:
            a2.xaxis.set_major_locator(xloc)
            a2.xaxis.set_major_formatter(xfmt)
    f.legend(
        handles=[
            Patch(color=D.C_BLUE, label='+1 (зростання)'),
            Patch(color=D.C_RED, label='−1 (спадання)'),
            Patch(color=LGREY, label='0 — відкидається'),
        ],
        loc='lower center',
        ncol=3,
        bbox_to_anchor=(0.5 + (L - 0.15) / 2 / FW, 0.0),
        borderaxespad=0.1,
    )
    D.save(f, "fig/fig3_2b.png")
    f, a3 = D.subplots(1, 1, D.FULL, 5.6)
    cols = {5: '#7fb2e5', 14: D.C_BLUE, 21: D.C_GREEN, 42: D.C_ORANGE, 63: D.C_RED}
    mm = m.values
    for h, cl in cols.items():
        y, _ = T.target("SPX", h)
        a3.plot(dd[mm], y[mm], color=cl, lw=1.0 if h != 14 else 1.5, label=f"h = {h}")
    a3.set_ylabel(r'$\ln \mathrm{RV}^{(h)}$')
    a3.legend(loc='upper left', ncol=5, columnspacing=1.0, handlelength=1.3)
    a3.set_xlim(s0, s1)
    a3.xaxis.set_major_locator(xloc)
    a3.xaxis.set_major_formatter(xfmt)
    lo_, hi_ = a3.get_ylim()
    a3.set_ylim(lo_, hi_ + 0.22 * (hi_ - lo_))
    D.save(f, "fig/fig3_2c.png")

# ================= рис. 3.3 (а–г): архітектури, кожна — окремий підрисунок шириною 8,1 см
FC_IN, FC_REC, FC_CNN, FC_ATT, FC_OUT = '#eef3fb', '#fbefe8', '#eaf6f0', '#fbf5e3', '#f0f0ee'


def arch_chain(ax, x, y, w, items, gap=0.32, fs=10):
    """Ланцюжок блоків схеми архітектури (згори донизу)."""
    out = []
    for t, fc, h in items:
        nl = D.wrap(ax, t, w - 0.24, fs).count('\n') + 1
        h = max(h, nl * fs / 72 * 2.54 * 1.2 + 0.24)
        wbox(ax, x, y, w, h, t, fs=fs, fc=fc, lw=0.6, pad=0.12)
        if out:
            arrow(ax, x + w / 2, out[-1][1] + out[-1][3], x + w / 2, y, lw=0.7, ms=7)
        out.append((x, y, w, h))
        y += h + gap
    return out


def crop(f, ax, bottom):
    """Обрізає схему по нижньому краю."""
    W = f.get_size_inches()[0] / D.CM
    H = bottom + 0.05
    f.set_size_inches(W * D.CM, H * D.CM)
    ax.set_ylim(H, 0)


def hybrid(fname, title, rec, cnn, merge, wl=3.05, H=12):
    """Схема гібридної мережі: рекурентна або увагова гілка, згорткова гілка, об'єднання, вихідний шар."""
    W = D.HALF
    f, ax = D.scheme(W, H)
    text(ax, W / 2, 0.25, title, fs=D.FS, fontweight='bold')
    wbox(ax, 0.05, 0.6, W - 0.1, 0.62, 'вхід: $L\\times p$ (30 днів × ознаки)', fs=10, fc=FC_IN, lw=0.6, pad=0.1)
    wr = W - 0.1 - wl - 0.2
    xl, xr = 0.05, 0.05 + wl + 0.2
    y0 = 1.6
    Lc = arch_chain(ax, xl, y0, wl, rec)
    Rc = arch_chain(ax, xr, y0, wr, cnn)
    for b in (Lc[0], Rc[0]):
        arrow(ax, b[0] + b[2] / 2, 1.22, b[0] + b[2] / 2, y0, lw=0.7, ms=7)
    ybot = max(Lc[-1][1] + Lc[-1][3], Rc[-1][1] + Rc[-1][3]) + 0.4
    M = arch_chain(ax, 0.05, ybot, W - 0.1, merge)
    for b in (Lc[-1], Rc[-1]):
        arrow(ax, b[0] + b[2] / 2, b[1] + b[3], b[0] + b[2] / 2 + (W / 2 - b[0] - b[2] / 2) * 0.4, ybot, lw=0.7, ms=7)
    crop(f, ax, M[-1][1] + M[-1][3])
    D.save(f, f"fig/{fname}")


if want('3_3'):
    cb = lambda k, fl: (f'Conv1D: {fl}, $k$ = {k}; BN, ReLU', FC_CNN, 0.98)
    out2 = ('dropout; вихід: 2 класи, softmax (напрям) або 1 лінійний (волатильність)', FC_OUT, 0.98)
    hybrid(
        'fig3_3a.png',
        'LSTM-FCN',
        [
            ('LSTM, 8 одиниць (рекурсія за днями)', FC_REC, 0.98),
            ('останній стан $h_t$', FC_REC, 0.62),
            ('dropout 0,8', FC_REC, 0.62),
        ],
        [cb(8, 128), cb(5, 256), cb(3, 128), ('усереднення за часом', FC_CNN, 0.62)],
        [('конкатенація: 8 + 128', FC_OUT, 0.62), out2],
    )
    hybrid(
        'fig3_3b.png',
        'GRU-FCN',
        [('GRU, 8 одиниць (рекурсія за днями)', FC_REC, 0.98), ('останній стан $h_t$', FC_REC, 0.62)],
        [cb(7, 128), cb(5, 256), cb(3, 128), ('усереднення за часом', FC_CNN, 0.62)],
        [('конкатенація: 8 + 128', FC_OUT, 0.62), out2],
    )
    # MACNN: стеки ліворуч, будова блоку MA праворуч
    W, H = D.HALF, 13
    f, ax = D.scheme(W, H)
    text(ax, W / 2, 0.25, 'MACNN', fs=D.FS, fontweight='bold')
    wl = 3.75
    wr = W - 0.1 - wl - 0.25
    S = arch_chain(
        ax,
        0.05,
        0.6,
        wl,
        [
            ('вхід: $L\\times p$', FC_IN, 0.62),
            ('стек 1: 2 блоки MA, 3\u00a0×\u00a032 фільтри', FC_CNN, 0.98),
            ('max-pooling 3, крок 2', FC_OUT, 0.62),
            ('стек 2: 2 блоки MA, 3\u00a0×\u00a064 фільтри', FC_CNN, 0.98),
            ('max-pooling 3, крок 2', FC_OUT, 0.62),
            ('стек 3: 2 блоки MA, 3\u00a0×\u00a0128 фільтрів', FC_CNN, 0.98),
            ('усереднення за часом (384)', FC_OUT, 0.98),
            ('dropout; вихід: softmax (2 класи) або 1 лінійний', FC_OUT, 0.98),
        ],
        gap=0.27,
    )
    xr = 0.05 + wl + 0.25
    text(ax, xr + wr / 2, 0.75, 'блок MA ($C$ = 3$f$)', fs=10, fontstyle='italic')
    B = arch_chain(
        ax,
        xr,
        1.1,
        wr,
        [
            ('Conv1D: $f$; $k$\u00a0=\u00a03, 6, 12 паралельно', FC_CNN, 1.32),
            ('конкатенація; BN, ReLU', FC_CNN, 0.98),
            ('усереднення за часом\u00a0→\u00a0$z$', FC_ATT, 0.98),
            ('ваги каналів: $s$ = σ($W_2$ ReLU($W_1 z$)), $W_1$: $C$\u00a0→\u00a0$C$/16', FC_ATT, 1.68),
            ('множення каналів на $s$', FC_ATT, 0.98),
        ],
        gap=0.27,
    )
    line(ax, [S[1][0] + S[1][2], B[0][0]], [S[1][1] + S[1][3] / 2, B[0][1] + B[0][3] / 2], ls=':', lw=0.7, color='0.4')
    crop(f, ax, max(S[-1][1] + S[-1][3], B[-1][1] + B[-1][3]))
    D.save(f, "fig/fig3_3c.png")
    # TapNet
    W, H = D.HALF, 13
    f, ax = D.scheme(W, H)
    text(ax, W / 2, 0.25, 'TapNet', fs=D.FS, fontweight='bold')
    wbox(ax, 0.05, 0.6, W - 0.1, 0.62, 'вхід: $L\\times p$ (30 днів × ознаки)', fs=10, fc=FC_IN, lw=0.6, pad=0.1)
    wl = 2.75
    wr = W - 0.1 - wl - 0.2
    xl, xr = 0.05, 0.05 + wl + 0.2
    y0 = 1.55
    Lc = arch_chain(
        ax,
        xl,
        y0,
        wl,
        [
            ('LSTM, 128 одиниць (за днями)', FC_REC, 0.98),
            ('dropout 0,8', FC_REC, 0.62),
            ('самоувага', FC_ATT, 0.62),
            ('усереднення за часом (128)', FC_REC, 0.98),
        ],
        gap=0.27,
    )
    Rc = arch_chain(
        ax,
        xr,
        y0,
        wr,
        [
            ('3 групи випадкових ознак (по $\\lfloor2p/3\\rfloor$\u00a0=\u00a082 при p\u00a0=\u00a0124)', FC_IN, 1.32),
            ('Conv1D: 128, $k$ = 8 — своя для групи; BN, LeakyReLU, dropout 0,5', FC_CNN, 1.32),
            ('Conv1D: 128, $k$ = 5; 64, $k$ = 3 — спільні; BN, LeakyReLU', FC_CNN, 1.32),
            ('самоувага; усереднення за часом (3\u00a0×\u00a064)', FC_ATT, 0.98),
        ],
        gap=0.27,
    )
    for b in (Lc[0], Rc[0]):
        arrow(ax, b[0] + b[2] / 2, 1.22, b[0] + b[2] / 2, y0, lw=0.7, ms=7)
    ybot = max(Lc[-1][1] + Lc[-1][3], Rc[-1][1] + Rc[-1][3]) + 0.4
    M = arch_chain(
        ax,
        0.05,
        ybot,
        W - 0.1,
        [
            ('конкатенація: 128 + 192 = 320', FC_OUT, 0.62),
            ('повнозв\'язні шари 250 (BN) і 150', FC_OUT, 0.62),
            ('dropout; вихід: softmax (2 класи) або 1 лінійний', FC_OUT, 0.98),
        ],
        gap=0.27,
    )
    for b in (Lc[-1], Rc[-1]):
        arrow(ax, b[0] + b[2] / 2, b[1] + b[3], b[0] + b[2] / 2 + (W / 2 - b[0] - b[2] / 2) * 0.4, ybot, lw=0.7, ms=7)
    crop(f, ax, M[-1][1] + M[-1][3])
    D.save(f, "fig/fig3_3d.png")

# ================= рис. 3.4 (а–в)
if want('3_4'):
    import targets as T
    from wf import bounds, blocks

    EV = pd.read_csv("folds/test_events.csv", parse_dates=["t0"])
    B = 301
    C_TR, C_VAL, C_NV = D.C_BLUE, D.C_ORANGE, '#ffd7a8'
    for j, a in enumerate(A):
        last = j == 2
        f, ax = D.subplots(1, 1, D.FULL, 6.6 if last else 4.4)
        d = pd.DatetimeIndex(T.dates(a))
        n, ts, folds = bounds(a)
        bl = blocks(a)
        num = lambda i: mdates.date2num(d[min(max(i, 0), len(d) - 1)])
        nr = len(folds) + 1
        hh = 0.66
        for r, (v0, v1) in enumerate(folds):
            y = nr - 1 - r
            ax.barh(y, num(v0 - B) - num(0), left=num(0), height=hh, color=C_TR, lw=0)
            ax.barh(
                y,
                num(v0) - num(v0 - B),
                left=num(v0 - B),
                height=hh,
                color='white',
                hatch='////',
                edgecolor=GREY,
                lw=0.3,
            )
            ax.barh(y, num(v1 - 1) - num(v0), left=num(v0), height=hh, color=C_VAL, lw=0)
            if r == 4:
                ax.barh(y, num(v1 - 1) - num(ts - 63), left=num(ts - 63), height=hh, color=C_NV, lw=0)
                ax.barh(
                    y,
                    num(v1 - 1) - num(ts - 21),
                    left=num(ts - 21),
                    height=hh,
                    color='white',
                    hatch='xxxx',
                    edgecolor=C_VAL,
                    lw=0.3,
                )
        y = 0
        ax.barh(y, num(ts - B) - num(0), left=num(0), height=hh, color=C_TR, lw=0)
        ax.barh(
            y, num(ts) - num(ts - B), left=num(ts - B), height=hh, color='white', hatch='////', edgecolor=GREY, lw=0.3
        )
        ax.barh(y, num(n - 1) - num(ts), left=num(ts), height=hh, color=INK, lw=0)
        for s_, e_ in bl[1:]:
            ax.plot([num(s_)] * 2, [y - hh / 2, y + hh / 2], color='white', lw=1.0, solid_capstyle='butt')
        for _, ev in EV[EV.asset == a].iterrows():
            if ev.t0 >= d[folds[0][0]]:
                ax.plot(mdates.date2num(ev.t0), nr - 0.3, 'v', ms=5, color=INK, mec='white', mew=0.3, clip_on=False)
        ax.set_yticks(range(nr))
        ax.set_yticklabels(['тест'] + [f'{i}' for i in range(5, 0, -1)])
        D.plain(ax)
        ax.set_ylim(-0.6, nr - 0.05)
        ax.xaxis_date()
        ax.xaxis.set_major_locator(mdates.YearLocator(4 if a != "BTC" else 2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
        ax.xaxis.set_minor_locator(mdates.YearLocator(1))
        ax.tick_params(axis='x', which='minor', bottom=True)
        ax.set_xlim(num(0) - 30, num(n - 1) + 30)
        ax.tick_params(axis='y', length=0)
        for sp in ('top', 'right'):
            ax.spines[sp].set_visible(False)
        ax.set_ylabel('відрізок')
        nb = len(bl)
        word = 'річні блоки' if nb < 5 else 'річних блоків'
        ax.set_title(
            f"тест — {d[ts].strftime('%m.%Y')}–{d[-1].strftime('%m.%Y')}, {nb} {word}", fontsize=D.FS_SMALL, loc='left'
        )
        if last:
            f.legend(
                handles=[
                    Patch(color=C_TR, label='навчальна частина'),
                    Patch(fc='white', hatch='////', ec=GREY, lw=0.3, label='буфер 301 день'),
                    Patch(color=C_VAL, label='валідаційний відрізок'),
                    Patch(fc='white', hatch='xxxx', ec=C_VAL, lw=0.3, label='не оцінюється (h ≤ 21)'),
                    Patch(color=C_NV, label='не оцінюється додатково (h = 63)'),
                    Patch(color=INK, label='тест (риски — межі річних блоків)'),
                    Line2D([], [], marker='v', ls='', color=INK, ms=5, label='головна подія каталогу'),
                ],
                loc='outside lower center',
                ncol=3,
                fontsize=D.FS_SMALL,
                columnspacing=1.0,
                handlelength=1.3,
            )
        D.save(f, f"fig/fig3_4{'abc'[j]}.png")
print('ok')
