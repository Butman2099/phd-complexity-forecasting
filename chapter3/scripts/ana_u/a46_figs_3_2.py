"""Протокол v3.0 — аналіз, крок 7: рисунки 3.5–3.9 підрозділу 3.2 (прогноз напряму).

  3.5 (а–в) — приріст ROC-AUC від індикаторів (ΔAUC з 95 % ДІ), h = 14, за методами розмітки FH / TB / TS;
  3.6 (а–в) — медіана ΔAUC за горизонтами для трьох активів;
  3.7       — середні ранги 16 моделей за ROC-AUC (критерій Фрідмана, критична різниця Немені);
  3.8 (а, б) — абляція груп індикаторів для класичних моделей;
  3.9 (а–в) — капітал стратегії «довга позиція або поза ринком», h = 14, мітка TB.
Нових розрахунків на тесті немає: числа — з analysis/u3 (a40–a44), прогнози для рис. 3.9 — analysis/u3/dir_pred.parquet
                                          (a40).
Кожна частина — окремий файл fig/fig3_N{a,b,...}.png. Стиль — common/figstyle.py; функцію cd_diagram використовує a47.
Запуск: python scripts/ana_u/a46_figs_3_2.py [3_5,3_6,...]   (без аргументу — усі рисунки)
"""

import os, sys

R = os.environ.get("R3_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
os.chdir(R)
A = os.path.join(R, "analysis", "u3")
FIG = os.path.join(R, "fig")
for p in ("ana", "exp", "exp_d", "uni", "vol"):
    sys.path.insert(0, os.path.join(R, "scripts", p))
sys.path.insert(
    0,
    os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))), "common"
    ),
)
import numpy as np, pandas as pd
import figstyle as D
import matplotlib, matplotlib.pyplot as plt, matplotlib.ticker as mt, matplotlib.dates as mdates
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

D.setup()
ONLY = sys.argv[1].split(',') if len(sys.argv) > 1 else None


def want(k):
    return ONLY is None or k in ONLY


INK, GREY, LGREY = D.INK, '#8f8f8f', '#dcdcdc'
AS = ["SPX", "BTC", "BRENT"]
AN = {"SPX": "S&P 500", "BTC": "BTC-USD", "BRENT": "Brent"}
LB = ["FH", "TB", "TS"]
HS = [5, 14, 21, 42, 63]
ML = ["LR", "Ridge", "SGD", "kNN", "RF", "GP", "HGB"]
HYB = ["LSTMFCN", "GRUFCN", "MACNN", "TapNet"]
MN = {
    "LR": "LR",
    "Ridge": "Ridge",
    "SGD": "SGD",
    "kNN": "k-NN",
    "RF": "RF",
    "GP": "GP",
    "HGB": "бустинг",
    "LSTMFCN": "LSTM-FCN",
    "GRUFCN": "GRU-FCN",
    "MACNN": "MACNN",
    "TapNet": "TapNet",
    "FCN": "FCN",
    "ResNet": "ResNet",
    "InceptionTime": "InceptionTime",
    "RNN": "RNN",
    "GRU": "GRU",
}
CC = {"класичні": D.C_BLUE, "гібридні": D.C_RED}
CM = D.CM
fmt2 = mt.FuncFormatter(lambda x, _: f"{x:.2f}".replace(".", ",").replace("-", "−"))
fmtg = D.fmt_comma()


def save(fig, name):
    D.save(fig, os.path.join(FIG, name))


def row_axes(n, H, L0=1.55, L=0.95, Rm=0.15, T=0.55, B=1.05, W=D.FULL):
    """n окремих рисунків в одному рядку (сумарна ширина W): однакова висота й однакова ширина області побудови;
    перший має ліве поле L0 під підписи осі y, решта — L (лише підписи поділок). Повертає [(fig, ax)]."""
    pw = (W - L0 - (n - 1) * L - n * Rm) / n
    out = []
    for i in range(n):
        lm = L0 if i == 0 else L
        fw = lm + pw + Rm
        f = plt.figure(figsize=(fw * CM, H * CM))
        ax = f.add_axes([lm / fw, B / H, pw / fw, (H - T - B) / H])
        out.append((f, ax))
    return out


H6 = pd.read_csv(os.path.join(A, "dir_h6.csv"))
H6["better"] = (H6.d > 0) & (H6.dm < 0) & (H6.q_bh < 0.05)
H6["worse"] = (H6.d < 0) & (H6.dm > 0) & (H6.q_bh < 0.05)

# ================= рис. 3.5 — ΔAUC з ДІ, h = 14; частини — розмітки, панелі — активи
if want('3_5'):
    rows = [("класичні", m) for m in ML] + [("гібридні", m) for m in HYB]
    ys = np.array([i + (0.6 if c == "гібридні" else 0) for i, (c, _) in enumerate(rows)])
    ymax = ys.max()
    for li, l in enumerate(LB):
        FW, FH = D.FULL, 6.6
        L = 2.05
        gap = 0.3
        pw = (FW - L - 2 * gap - 0.15) / 3
        T, B = 0.55, 1.15
        f = plt.figure(figsize=(FW * CM, FH * CM))
        for j, a in enumerate(AS):
            ax = f.add_axes([(L + j * (pw + gap)) / FW, B / FH, pw / FW, (FH - T - B) / FH])
            for (cls, m), yy in zip(rows, ys):
                r = H6[(H6.asset == a) & (H6.h == 14) & (H6.label == l) & (H6.model == m)].iloc[0]
                c = CC[cls]
                mk = "o" if cls == "класичні" else "s"
                y = ymax - yy
                ax.plot([r.ci_lo, r.ci_hi], [y] * 2, color=c, lw=0.9, alpha=0.75, solid_capstyle='round')
                if r.better:
                    ax.plot(r.d, y, mk, ms=5, mfc=c, mec=c, mew=0.8)
                elif r.worse:
                    ax.plot(r.d, y, mk, ms=5, mfc='white', mec=INK, mew=1.0)
                    ax.plot(r.d, y, 'x', ms=3.4, color=INK, mew=0.9)
                else:
                    ax.plot(r.d, y, mk, ms=4.4, mfc='white', mec=c, mew=0.9)
            ax.axvline(0, color=GREY, lw=0.7, ls='--')
            ax.set_title(AN[a])
            ax.set_xlim(-0.36, 0.42)
            ax.xaxis.set_major_locator(mt.MultipleLocator(0.2))
            ax.xaxis.set_minor_locator(mt.MultipleLocator(0.1))
            ax.xaxis.set_major_formatter(fmtg)
            ax.set_ylim(-0.7, ymax + 0.7)
            ax.set_yticks(ymax - ys)
            D.no_minor(ax, x=False)
            ax.tick_params(axis='y', which='both', left=False, right=False)
            ax.set_yticklabels([MN[m] for _, m in rows] if j == 0 else [], fontsize=D.FS_SMALL)
            ax.grid(axis='x', color=LGREY, lw=0.4)
            ax.set_axisbelow(True)
            if j == 1:
                ax.set_xlabel("AUC(T + E + C) − AUC(T + E)")
        save(f, f"fig3_5{'abc'[li]}.png")

# ================= рис. 3.6 — медіана ΔAUC за горизонтами
if want('3_6'):
    xs = np.arange(len(HS))
    allv = []
    figs = row_axes(3, 6.2, L0=1.75, L=1.15, T=0.6, B=1.15)
    for (f, ax), a in zip(figs, AS):
        for cls, dx in (("класичні", -0.07), ("гібридні", 0.07)):
            q = [H6[(H6.asset == a) & (H6.h == h) & (H6.cls == cls)].d for h in HS]
            med = [s.median() for s in q]
            lo = [s.quantile(0.25) for s in q]
            hi = [s.quantile(0.75) for s in q]
            allv += lo + hi
            ax.vlines(xs + dx, lo, hi, color=CC[cls], lw=2.6, alpha=0.35)
            ax.plot(
                xs + dx,
                med,
                '-o' if cls == "класичні" else '-s',
                color=CC[cls],
                ms=4.5,
                mfc=CC[cls],
                mec='white',
                mew=0.6,
                label=cls,
            )
        ax.axhline(0, color=GREY, lw=0.7, ls='--')
        ax.set_xticks(xs)
        ax.set_xticklabels([str(h) for h in HS])
        D.no_minor(ax, y=False)
        ax.set_xlabel("$h$, днів")
        ax.set_title(AN[a])
        ax.grid(axis='y', color=LGREY, lw=0.4)
        ax.set_axisbelow(True)
    lo, hi = min(allv), max(allv)
    pad = 0.06 * (hi - lo)
    for i, ((f, ax), a) in enumerate(zip(figs, AS)):
        ax.set_ylim(lo - pad, hi + pad)
        ax.yaxis.set_major_locator(mt.MultipleLocator(0.05))
        ax.yaxis.set_major_formatter(fmtg)
        if i == 0:
            ax.set_ylabel("ΔAUC")
            ax.legend(loc='lower left', fontsize=D.FS_SMALL, handlelength=1.4)
        save(f, f"fig3_6{'abc'[i]}.png")


# ================= критична різниця Немені (спільна функція для 3.7 і 3.13)
def cd_diagram(rk, CD, kind, KC, lo_r, hi_r, fname, H):
    """Діаграма критичної різниці Немені: середні ранги моделей і групи, ранги яких не відрізняються."""
    FW = D.FULL
    f = plt.figure(figsize=(FW * CM, H * CM))
    ax = f.add_axes([0, 0, 1, 1])
    ax.axis('off')
    x0, x1 = 4.3, FW - 4.3
    X = lambda r: x0 + (r - lo_r) / (hi_r - lo_r) * (x1 - x0)
    ax.set_xlim(0, FW)
    ax.set_ylim(H, 0)
    ya = 1.55
    ax.plot([x0, x1], [ya, ya], color=INK, lw=0.9)
    for t in range(lo_r, hi_r + 1):
        ax.plot([X(t)] * 2, [ya, ya - 0.12], color=INK, lw=0.7)
        ax.text(X(t), ya - 0.18, str(t), ha='center', va='bottom', fontsize=D.FS_TICK)
    ax.plot([X(lo_r), X(lo_r + CD)], [0.55, 0.55], color=INK, lw=1.3)
    for xx in (X(lo_r), X(lo_r + CD)):
        ax.plot([xx] * 2, [0.45, 0.65], color=INK, lw=1.0)
    ax.text(X(lo_r + CD / 2), 0.42, f"CD = {CD:.2f}".replace(".", ","), ha='center', va='bottom', fontsize=D.FS_TICK)
    names = list(rk.index)
    n = len(names)
    half = (n + 1) // 2
    step = (H - ya - 1.45) / half
    for i, m in enumerate(names):
        r = rk[m]
        left = i < half
        yy = ya + 0.75 + step * (i if left else (n - 1 - i))
        xt = x0 - 0.2 if left else x1 + 0.2
        c = KC[kind(m)]
        ax.plot([X(r), X(r)], [ya, yy], color=c, lw=0.9)
        ax.plot([X(r), xt], [yy, yy], color=c, lw=0.9)
        ax.plot(X(r), ya, 'o', ms=4, color=c)
        ax.text(
            xt + (-0.1 if left else 0.1),
            yy,
            f"{MN.get(m, m)} ({r:.1f})".replace(".", ","),
            ha='right' if left else 'left',
            va='center',
            fontsize=D.FS_SMALL,
        )
    cl = []
    for i in range(n):
        j = i
        while j + 1 < n and rk.iloc[j + 1] - rk.iloc[i] < CD:
            j += 1
        if j > i and not any(a_ <= i and j <= b_ for a_, b_ in cl):
            cl.append((i, j))
    for k, (i, j) in enumerate(cl):
        yy = ya + 0.22 + 0.13 * k
        ax.plot([X(rk.iloc[i]) - 0.08, X(rk.iloc[j]) + 0.08], [yy, yy], color=INK, lw=2.2, solid_capstyle='round')
    f.legend(
        handles=[Line2D([], [], color=KC[k], lw=1.6, label=k) for k in KC],
        loc='lower center',
        ncol=len(KC),
        bbox_to_anchor=(0.5, 0.0),
        fontsize=D.FS_SMALL,
        columnspacing=1.2,
        handlelength=1.5,
        borderaxespad=0.1,
    )
    save(f, fname)


if want('3_7'):
    RK = pd.read_csv(os.path.join(A, "dir_h9_ranks.csv"), index_col=0)
    CD = float(RK.CD_nemenyi.iloc[0])
    rk = RK.avg_rank.sort_values()
    kind = lambda m: "класичні" if m in ML else ("гібридні" if m in HYB else "еталонні")
    cd_diagram(
        rk, CD, kind, {"класичні": D.C_BLUE, "гібридні": D.C_RED, "еталонні": D.C_GREEN}, 5, 12, "fig3_7.png", 8.0
    )

# ================= рис. 3.8 — абляція (а) h = 14; (б) за горизонтами
if want('3_8'):
    H8 = pd.read_csv(os.path.join(A, "dir_h8.csv"))
    H8 = H8[H8.cls == "класичні"]
    S8 = pd.read_csv(os.path.join(A, "dir_h8_summary.csv"))
    COLS = [("додавання", g) for g in ["ENT", "MF", "RQA", "NVG"]] + [
        ("вилучення", g) for g in ["ENT", "MF", "RQA", "NVG"]
    ]
    cmap = LinearSegmentedColormap.from_list("div", [D.C_RED, "#f7f7f5", D.C_BLUE])
    norm = TwoSlopeNorm(vmin=-0.08, vcenter=0, vmax=0.08)

    def panel(fname, keys, rowlab, get, mark):
        nr = len(keys)
        FW = D.FULL
        L = 3.15
        RC = 2.0
        rh = 0.5
        T, B = 0.75, 0.65
        FH = T + nr * rh + B
        f = plt.figure(figsize=(FW * CM, FH * CM))
        ax = f.add_axes([L / FW, B / FH, (FW - L - RC) / FW, nr * rh / FH])
        Z = np.array([[get(k, t, g) for (t, g) in COLS] for k in keys])
        ax.imshow(Z, cmap=cmap, norm=norm, aspect='auto')
        for i, k in enumerate(keys):
            for j, (t, g) in enumerate(COLS):
                s = (f"{Z[i, j]:+.2f}" if abs(Z[i, j]) >= 0.005 else "0,00").replace(".", ",").replace("-", "−")
                mk = mark(k, t, g)
                ax.text(
                    j,
                    i,
                    s + mk,
                    ha='center',
                    va='center',
                    fontsize=D.FS_DENSE,
                    color=INK,
                    fontweight='bold' if mk else 'normal',
                )
        ax.set_xticks(range(len(COLS)))
        ax.set_xticklabels([g for _, g in COLS], fontsize=D.FS_SMALL)
        ax.set_yticks(range(nr))
        ax.set_yticklabels(rowlab, fontsize=D.FS_SMALL)
        D.plain(ax)
        ax.tick_params(which='both', length=0, top=False, bottom=False)
        ax.axvline(3.5, color='white', lw=3)
        for y_ in range(3 if nr == 9 else 5, nr, 3 if nr == 9 else 5):
            ax.axhline(y_ - 0.5, color='white', lw=3)
        ax.text(1.5, -0.75, "додавання до T + E", ha='center', va='bottom', fontsize=D.FS_SMALL)
        ax.text(5.5, -0.75, "вилучення з T + E + C", ha='center', va='bottom', fontsize=D.FS_SMALL)
        for s_ in ax.spines.values():
            s_.set_visible(False)
        cax = f.add_axes([(FW - RC + 0.25) / FW, B / FH, 0.28 / FW, nr * rh / FH])
        cb = f.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax)
        cb.ax.yaxis.set_major_formatter(fmt2)
        cb.set_label("медіана ΔAUC", fontsize=D.FS_SMALL)
        cb.ax.tick_params(labelsize=D.FS_SMALL)
        cb.outline.set_linewidth(0.5)
        save(f, fname)

    kA = [(a, l) for a in AS for l in LB]

    def getA(k, t, g):
        a, l = k
        return H8[(H8.asset == a) & (H8.h == 14) & (H8.label == l) & (H8.type == t) & (H8.group == g)].d.median()

    def markA(k, t, g):
        a, l = k
        c = S8[(S8.asset == a) & (S8.h == 14) & (S8.label == l) & (S8.type == t) & (S8.group == g)].conclusion.iloc[0]
        return "*" if c != "не встановлено" else ""

    panel("fig3_8a.png", kA, [f"{AN[a]}, {l}" for a, l in kA], getA, markA)
    kB = [(a, h) for a in AS for h in HS]

    def getB(k, t, g):
        a, h = k
        return H8[(H8.asset == a) & (H8.h == h) & (H8.type == t) & (H8.group == g)].d.median()

    def markB(k, t, g):
        a, h = k
        c = S8[(S8.asset == a) & (S8.h == h) & (S8.type == t) & (S8.group == g) & (S8.conclusion != "не встановлено")]
        return "*" * len(c)

    panel("fig3_8b.png", kB, [f"{AN[a]}, $h$ = {h}" for a, h in kB], getB, markB)

# ================= рис. 3.9 — криві капіталу, h = 14, TB
if want('3_9'):
    import ana

    DP = pd.read_parquet(os.path.join(A, "dir_pred.parquet"))
    DP = DP[(DP.variant == "wf") & (DP.h == 14) & (DP.label == "TB")]
    GD = {
        k: dict(row=g.row.values, p=g.p.values) for k, g in DP.groupby(["asset", "h", "label", "kind", "model", "fs"])
    }
    DV = pd.read_csv(os.path.join(A, "dir_val.csv"))

    def best(a, kind):
        v = DV[(DV.asset == a) & (DV.h == 14) & (DV.label == "TB") & (DV.kind == kind) & (DV.fs == "TEC")]
        return v.loc[v.val.idxmax(), "model"]

    figs = row_axes(3, 9.0, L0=1.6, L=1.05, T=0.6, B=2.75)
    YT = {"SPX": [0.75, 1, 1.5, 2, 3], "BTC": [0.75, 1, 1.5, 2], "BRENT": [0.25, 0.5, 1, 2, 4]}
    for i, ((f, ax), a) in enumerate(zip(figs, AS)):
        dts, _, _ = ana.prices(a)
        rows = GD[(a, 14, "TB", "ml", "LR", "TE")]["row"]
        bm, bh_ = best(a, "ml"), best(a, "hyb")
        lines = [
            ("купівля й утримання", None, GREY, '-'),
            (f"{MN[bm]}, T + E", ("ml", bm, "TE"), D.C_BLUE, '--'),
            (f"{MN[bm]}, T + E + C", ("ml", bm, "TEC"), D.C_BLUE, '-'),
            (f"{MN[bh_]}, T + E + C", ("hyb", bh_, "TEC"), D.C_RED, '-'),
        ]
        for name, key, c, ls in lines:
            if key is None:
                ret, pos = ana.strat_returns(a, rows, np.ones(len(rows)), "long", 1.0)  # купівля й утримання
            else:
                q = GD[(a, 14, "TB", key[0], key[1], key[2])]
                assert np.array_equal(q["row"], rows)
                ret, pos = ana.strat_returns(a, rows, q["p"], "long", 1.0)
            r1 = ana.prices(a)[2][rows]
            ok = np.isfinite(r1)
            d = dts[rows][ok]
            eq = np.cumprod(1 + ret)
            sr = ret.mean() / ret.std(ddof=1) * np.sqrt(ana.PER[a])
            ax.plot(d, eq, color=c, ls=ls, lw=1.1 if key else 1.3, label=f"{name} ({sr:.2f})".replace(".", ","))
        ax.set_yscale('log')
        ax.yaxis.set_major_locator(mt.FixedLocator(YT[a]))
        ax.yaxis.set_major_formatter(fmtg)
        ax.yaxis.set_minor_locator(mt.NullLocator())
        ax.axhline(1, color=GREY, lw=0.5)
        ax.set_title(AN[a])
        ax.grid(axis='y', color=LGREY, lw=0.4)
        ax.set_axisbelow(True)
        ax.xaxis.set_major_locator(mdates.YearLocator(2 if a != "BTC" else 1))
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
        ax.xaxis.set_minor_locator(mdates.YearLocator(1) if a != "BTC" else mdates.MonthLocator(bymonth=[1, 4, 7, 10]))
        if i == 0:
            ax.set_ylabel("капітал (лог. шкала)")
        f.legend(
            *ax.get_legend_handles_labels(),
            loc='lower left',
            bbox_to_anchor=(0.0, 0.0),
            fontsize=D.FS_DENSE,
            handlelength=1.5,
            borderaxespad=0.15,
            labelspacing=0.25,
        )
        save(f, f"fig3_9{'abc'[i]}.png")
print("ok")
