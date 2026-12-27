"""Протокол v3.0 — аналіз, крок 8: рисунки 3.10–3.14 підрозділу 3.3 (прогноз реалізованої волатильності).

  3.10 (а–в) — фактична річна волатильність наступних 14 днів і прогнози HAR, найкращих класичної і гібридної моделей;
  3.11 (а–в) — приріст від індикаторів ΔQLIKE з 95 % ДІ, h = 14;
  3.12 (а, б) — точність за горизонтами: медіана ΔQLIKE і різниці з базами;
  3.13       — середні ранги 21 прогнозу за QLIKE (критерій Фрідмана, критична різниця Немені; функція cd_diagram з
               a46);
  3.14 (а, б) — різниця приростів у кризових режимах і поза ними для двох задач.
Нових розрахунків на тесті немає: числа — з analysis/u3 (a40–a44), прогнози для рис. 3.10 — analysis/u3/vol_pred.parquet
                                          (a40).
Кожна частина — окремий файл fig/fig3_N{a,b,...}.png. Стиль — common/figstyle.py.
Запуск: python scripts/ana_u/a47_figs_3_3.py [3_10,3_11,...]   (без аргументу — усі рисунки)
"""

import os, sys

R = os.environ.get("R3_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
os.chdir(R)
A = os.path.join(R, "analysis", "u3")
FIG = os.path.join(R, "fig")
for p in ("ana", "exp", "exp_d", "uni", "vol"):
    sys.path.insert(0, os.path.join(R, "scripts", p))
sys.path[:0] = [
    os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))), "common"
    ),
    os.path.join(R, "scripts", "ana_u"),
]
import numpy as np, pandas as pd
import figstyle as D
import matplotlib, matplotlib.pyplot as plt, matplotlib.ticker as mt, matplotlib.dates as mdates
from matplotlib.lines import Line2D
import importlib.util

spec = importlib.util.spec_from_file_location('a46', os.path.join(R, "scripts", "ana_u", "a46_figs_3_2.py"))
D.setup()
ONLY = sys.argv[1].split(',') if len(sys.argv) > 1 else None


def want(k):
    return ONLY is None or k in ONLY


INK, GREY, LGREY = D.INK, '#8f8f8f', '#dcdcdc'
AS = ["SPX", "BTC", "BRENT"]
AN = {"SPX": "S&P 500", "BTC": "BTC-USD", "BRENT": "Brent"}
HS = [5, 14, 21, 42, 63]
ML = ["Lasso", "Ridge", "SGD", "kNN", "RF", "GP", "HGB"]
HYB = ["LSTMFCN", "GRUFCN", "MACNN", "TapNet"]
REF = ["FCN", "ResNet", "InceptionTime", "RNN", "GRU"]
MN = {
    "Lasso": "Lasso",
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
    "HAR": "HAR",
    "HARVIX": "HAR + VIX",
    "GARCH": "GARCH(1, 1)-t",
    "NAIVE": "NAIVE",
    "MEAN": "MEAN",
}
CC = {"класичні": D.C_BLUE, "гібридні": D.C_RED}
PER = {"SPX": 252, "BTC": 365, "BRENT": 252}
CM = D.CM
fmtg = D.fmt_comma()


def save(fig, name):
    D.save(fig, os.path.join(FIG, name))


def row_axes(n, H, L0=1.55, L=0.95, Rm=0.15, T=0.55, B=1.05, W=D.FULL):
    pw = (W - L0 - (n - 1) * L - n * Rm) / n
    out = []
    for i in range(n):
        lm = L0 if i == 0 else L
        fw = lm + pw + Rm
        f = plt.figure(figsize=(fw * CM, H * CM))
        ax = f.add_axes([lm / fw, B / H, pw / fw, (H - T - B) / H])
        out.append((f, ax))
    return out


VAL = pd.read_csv(os.path.join(A, "vol_val.csv")).fillna({"fs": ""})


def best(a, h, kind):
    v = VAL[(VAL.asset == a) & (VAL.h == h) & (VAL.kind == kind) & (VAL.fs == "TEC")]
    return v.loc[v.val.idxmin(), "model"]


H6 = pd.read_csv(os.path.join(A, "vol_h6.csv"))
H6["better"] = (H6.d < 0) & (H6.q_bh < 0.05)
H6["worse"] = (H6.d > 0) & (H6.q_bh < 0.05)

# ================= рис. 3.10
if want('3_10'):
    import ana

    VP = pd.read_parquet(os.path.join(A, "vol_pred.parquet"))
    VP = VP[(VP.variant == "wf") & (VP.h == 14)].fillna({"fs": ""})
    GV = {
        k: dict(row=g.row.values, rv=g.rv.values, sig2=g.sig2.values)
        for k, g in VP.groupby(["asset", "h", "kind", "model", "fs"])
    }
    for j, a in enumerate(AS):
        last = j == 2
        f, ax = D.subplots(1, 1, D.FULL, 6.6 if last else 5.3)
        dts, _, _ = ana.prices(a)
        har = GV[(a, 14, "base", "HAR", "")]
        rows = har["row"]
        d = dts[rows]
        bm, bh_ = best(a, 14, "ml"), best(a, 14, "hyb")
        k = 100 * np.sqrt(PER[a])
        ax.plot(d, k * np.sqrt(har["rv"]), color=GREY, lw=0.9, label="фактична $\\sqrt{\\mathrm{RV}_t^{(14)}}$")
        for name, key, c in (
            ("прогноз HAR", ("base", "HAR", ""), INK),
            (f"найкраща класична", ("ml", bm, "TEC"), D.C_BLUE),
            (f"найкраща гібридна", ("hyb", bh_, "TEC"), D.C_RED),
        ):
            q = GV[(a, 14) + key]
            assert np.array_equal(q["row"], rows)
            ax.plot(d, k * np.sqrt(q["sig2"]), color=c, lw=1.0, label=name)
        ax.set_yscale('log')
        ax.yaxis.set_major_formatter(fmtg)
        ax.yaxis.set_minor_formatter(mt.NullFormatter())
        ax.yaxis.set_major_locator(
            mt.FixedLocator(
                {"SPX": [5, 10, 20, 40, 80], "BTC": [20, 40, 60, 100], "BRENT": [10, 20, 40, 80, 160, 320]}[a]
            )
        )
        ax.text(
            0.01,
            0.97,
            f"класична — {MN[bm]}, гібридна — {MN[bh_]}",
            transform=ax.transAxes,
            ha='left',
            va='top',
            fontsize=D.FS_SMALL,
            bbox=dict(fc='white', ec='none', pad=1.0, alpha=0.85),
        )
        ax.grid(axis='y', color=LGREY, lw=0.4)
        ax.set_axisbelow(True)
        ax.xaxis.set_major_locator(mdates.YearLocator(1) if a != "BTC" else mdates.MonthLocator(bymonth=[1, 4, 7, 10]))
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y' if a != "BTC" else '%m.%Y'))
        if a == "BTC":
            ax.xaxis.set_minor_locator(mdates.MonthLocator())
        ax.set_ylabel("волатильність, % річних")
        ax.set_xlim(d[0], d[-1])
        lo_, hi_ = ax.get_ylim()
        ax.set_ylim(lo_, hi_ * 1.5)
        if last:
            f.legend(
                *ax.get_legend_handles_labels(),
                loc='outside lower center',
                ncol=4,
                fontsize=D.FS_SMALL,
                columnspacing=1.0,
                handlelength=1.5,
            )
        save(f, f"fig3_10{'abc'[j]}.png")

# ================= рис. 3.11 — ΔQLIKE з ДІ, h = 14
if want('3_11'):
    rows_ = [("класичні", m) for m in ML] + [("гібридні", m) for m in HYB]
    ys = np.array([i + (0.6 if c == "гібридні" else 0) for i, (c, _) in enumerate(rows_)])
    ymax = ys.max()
    XL = (-0.45, 0.7)
    figs = row_axes(3, 6.4, L0=2.0, L=0.25, T=0.6, B=1.15)
    for i, ((f, ax), a) in enumerate(zip(figs, AS)):
        for (cls, m), yy in zip(rows_, ys):
            r = H6[(H6.asset == a) & (H6.h == 14) & (H6.model == m)].iloc[0]
            c = CC[cls]
            mk = "o" if cls == "класичні" else "s"
            y = ymax - yy
            lo, hi = max(r.ci_lo, XL[0]), min(r.ci_hi, XL[1])
            ax.plot([lo, hi], [y] * 2, color=c, lw=0.9, alpha=0.75, solid_capstyle='round')
            if r.ci_hi > XL[1]:
                ax.annotate(
                    "", xy=(XL[1], y), xytext=(XL[1] - 0.05, y), arrowprops=dict(arrowstyle='->', color=c, lw=0.8)
                )
            if r.better:
                ax.plot(r.d, y, mk, ms=5, mfc=c, mec=c, mew=0.8)
            elif r.worse:
                ax.plot(r.d, y, mk, ms=5, mfc='white', mec=INK, mew=1.0)
                ax.plot(r.d, y, 'x', ms=3.4, color=INK, mew=0.9)
            else:
                ax.plot(r.d, y, mk, ms=4.4, mfc='white', mec=c, mew=0.9)
        ax.axvline(0, color=GREY, lw=0.7, ls='--')
        ax.set_title(AN[a])
        ax.set_xlim(*XL)
        ax.xaxis.set_major_locator(mt.MultipleLocator(0.4))
        ax.xaxis.set_minor_locator(mt.MultipleLocator(0.1))
        ax.xaxis.set_major_formatter(fmtg)
        ax.set_ylim(-0.7, ymax + 0.7)
        ax.set_yticks(ymax - ys)
        D.no_minor(ax, x=False)
        ax.tick_params(axis='y', which='both', left=False, right=False)
        ax.set_yticklabels([MN[m] for _, m in rows_] if i == 0 else [], fontsize=D.FS_SMALL)
        ax.grid(axis='x', color=LGREY, lw=0.4)
        ax.set_axisbelow(True)
        ax.set_xlabel("ΔQLIKE")
        save(f, f"fig3_11{'abc'[i]}.png")

# ================= рис. 3.12 — за горизонтами: (а) ΔQLIKE; (б) QLIKE − QLIKE(HAR)
if want('3_12'):
    P = pd.read_csv(os.path.join(A, "vol_h9_pairs.csv"))
    M = pd.read_csv(os.path.join(A, "vol_metrics.csv"))
    M = M[M.variant == "wf"]
    S6 = pd.read_csv(os.path.join(A, "vol_h6_summary.csv"))
    xs = np.arange(len(HS))
    for part in ("a", "b"):
        f, axs = D.subplots(1, 3, D.FULL, 6.4 if part == "a" else 7.2)
        for j, a in enumerate(AS):
            ax = axs[j]
            if part == "a":
                for cls, dx in (("класичні", -0.07), ("гібридні", 0.07)):
                    q = [H6[(H6.asset == a) & (H6.h == h) & (H6.cls == cls)].d for h in HS]
                    med = [s.median() for s in q]
                    lo = [s.quantile(0.25) for s in q]
                    hi = [s.quantile(0.75) for s in q]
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
                    for i_, h in enumerate(HS):
                        c = S6[(S6.cls == cls) & (S6.asset == a) & (S6.h == h)].conclusion.iloc[0]
                        if c != "не встановлено":
                            ax.text(
                                xs[i_] + dx,
                                hi[i_],
                                "↑" if c == "приріст" else "↓",
                                ha='center',
                                va='bottom',
                                fontsize=D.FS,
                                color=CC[cls],
                                fontweight='bold',
                            )
                ax.axhline(0, color=GREY, lw=0.7, ls='--')
                if j == 0:
                    ax.set_ylabel("ΔQLIKE")
                    ax.legend(loc='lower left', fontsize=D.FS_SMALL, handlelength=1.4)
                lo_, hi_ = ax.get_ylim()
                ax.set_ylim(lo_, hi_ + 0.08 * (hi_ - lo_))
            else:
                har = M[(M.asset == a) & (M.kind == "base") & (M.model == "HAR")].set_index("h").qlike
                for name, vals, c, mk, ls in (
                    (
                        "HAR + VIX",
                        [M[(M.asset == a) & (M.h == h) & (M.model == "HARVIX")].qlike.iloc[0] for h in HS],
                        INK,
                        'D',
                        '--',
                    ),
                    (
                        "GARCH(1, 1)-t",
                        [M[(M.asset == a) & (M.h == h) & (M.model == "GARCH")].qlike.iloc[0] for h in HS],
                        GREY,
                        'v',
                        '--',
                    ),
                    (
                        "найкраща класична",
                        [P[(P.asset == a) & (P.h == h)].q_ml.iloc[0] for h in HS],
                        D.C_BLUE,
                        'o',
                        '-',
                    ),
                    (
                        "найкраща гібридна",
                        [P[(P.asset == a) & (P.h == h)].q_hyb.iloc[0] for h in HS],
                        D.C_RED,
                        's',
                        '-',
                    ),
                    (
                        "найкраща еталонна",
                        [P[(P.asset == a) & (P.h == h)].q_ref.iloc[0] for h in HS],
                        D.C_GREEN,
                        '^',
                        '-',
                    ),
                ):
                    ax.plot(
                        xs,
                        np.array(vals) - har.loc[HS].values,
                        ls=ls,
                        marker=mk,
                        color=c,
                        ms=4.2,
                        mec='white',
                        mew=0.5,
                        label=name,
                    )
                ax.axhline(0, color=GREY, lw=0.7)
                if j == 0:
                    ax.set_ylabel("QLIKE − QLIKE(HAR)")
            ax.set_xticks(xs)
            ax.set_xticklabels([str(h) for h in HS])
            D.no_minor(ax, y=False)
            ax.set_xlabel("$h$, днів")
            ax.set_title(AN[a])
            ax.grid(axis='y', color=LGREY, lw=0.4)
            ax.set_axisbelow(True)
            ax.yaxis.set_major_formatter(fmtg)
        if part == "b":
            f.legend(
                *axs[0].get_legend_handles_labels(),
                loc='outside lower center',
                ncol=3,
                fontsize=D.FS_SMALL,
                columnspacing=1.0,
                handlelength=1.6,
            )
        save(f, f"fig3_12{part}.png")

# ================= рис. 3.13 — критична різниця Немені
if want('3_13'):
    _argv = sys.argv
    sys.argv = [sys.argv[0], 'none']  # a46 лише як бібліотека (жодного рисунка)
    a46 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(a46)
    a46.MN.update(MN)
    sys.argv = _argv
    RK = pd.read_csv(os.path.join(A, "vol_h9_ranks.csv"), index_col=0)
    CD = float(RK.CD_nemenyi.iloc[0])
    rk = RK.avg_rank.sort_values()
    kind = lambda m: "класичні" if m in ML else ("гібридні" if m in HYB else ("еталонні" if m in REF else "бази"))
    a46.cd_diagram(
        rk,
        CD,
        kind,
        {"бази": INK, "класичні": D.C_BLUE, "гібридні": D.C_RED, "еталонні": D.C_GREEN},
        4,
        18,
        "fig3_13.png",
        9.0,
    )

# ================= рис. 3.14 — режими (H7): (а) напрям; (б) волатильність
if want('3_14'):
    D7 = pd.read_csv(os.path.join(A, "dir_h7.csv"))
    V7 = pd.read_csv(os.path.join(A, "vol_h7.csv"))
    V7["diff"] = -V7["diff"]
    REG = [("кризові вікна", "кризові вікна"), ("верхній терціль волатильності", "верхній терциль")]
    keys = [(a, rg) for a in AS for rg, _ in REG]
    yk = np.array([i + 0.5 * (i // 2) for i in range(len(keys))])
    ymax = yk.max()
    W = D.FULL
    L0 = 4.55
    pw = (W - L0 - 0.6 - 0.3) / 2
    H = 7.0
    T, B = 0.3, 1.15
    for part, (Dd, xl) in enumerate(((D7, "медіана δ за ΔAUC"), (V7, "медіана −δ за ΔQLIKE"))):
        lm = L0 if part == 0 else 0.6
        fw = lm + pw + 0.3
        f = plt.figure(figsize=(fw * CM, H * CM))
        ax = f.add_axes([lm / fw, B / H, pw / fw, (H - T - B) / H])
        for (a, rg), y in zip(keys, yk):
            for cls, dy, mk in (("класичні", 0.15, 'o'), ("гібридні", -0.15, 's')):
                s = Dd[(Dd.asset == a) & (Dd.regime == rg) & (Dd.cls == cls)]["diff"]
                ax.plot(
                    [s.quantile(0.25), s.quantile(0.75)],
                    [ymax - y + dy] * 2,
                    color=CC[cls],
                    lw=2.4,
                    alpha=0.4,
                    solid_capstyle='butt',
                )
                ax.plot(
                    s.median(),
                    ymax - y + dy,
                    mk,
                    ms=5,
                    color=CC[cls],
                    mec='white',
                    mew=0.5,
                    label=cls if (a, rg) == keys[0] else None,
                )
        ax.axvline(0, color=GREY, lw=0.7, ls='--')
        ax.set_xlabel(xl)
        ax.grid(axis='x', color=LGREY, lw=0.4)
        ax.set_axisbelow(True)
        ax.xaxis.set_major_formatter(fmtg)
        ax.set_yticks(ymax - yk)
        ax.tick_params(axis='y', which='both', left=False, right=False)
        D.no_minor(ax, x=False)
        ax.set_yticklabels(
            [f"{AN[a]}: {dict(REG)[rg]}" for a, rg in keys] if part == 0 else [""] * len(keys), fontsize=D.FS_SMALL
        )
        ax.set_ylim(-0.6, ymax + 0.6)
        if part == 1:
            ax.set_xscale(
                'function',
                functions=(lambda x: np.arcsinh(np.asarray(x) / 0.1), lambda x: 0.1 * np.sinh(np.asarray(x))),
            )
            ax.set_xlim(-2.6, 0.8)
            ax.xaxis.set_major_locator(mt.FixedLocator([-2, -0.5, 0, 0.5]))
            ax.xaxis.set_minor_locator(mt.FixedLocator([-1, -0.2, 0.2]))
            ax.xaxis.set_major_formatter(fmtg)
        else:
            ax.legend(loc='lower left', fontsize=D.FS_SMALL, handlelength=1.0)
        save(f, f"fig3_14{'ab'[part]}.png")
print("ok")
