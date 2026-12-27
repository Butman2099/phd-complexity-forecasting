"""Протокол v3.0 — аналіз, крок 5: правила висновку, поправки між задачами і підсумок (табл. 3.7, 3.11, 3.15, Е.10).

Напрям, H6 і H8: критерій — ΔAUC, тест — DM на log-loss. Знаки ΔAUC і DM можуть розходитися (log-loss чутлива до
калібрування ймовірностей), тому правило висновку узгоджене: покращення — ΔAUC > 0 і DM < 0 з q < 0,05; погіршення —
ΔAUC < 0 і DM > 0 з q < 0,05. Стовпці *_literal і *_boot у *_rules.csv — допоміжні. Перевірки з DM з лагом 2h і HLN —
у підсумку лише там, де висновок змінюється (табл. Е.10). H11 і H13 — Вілкоксон і Пейдж за «задача × клас», Холм за 4.
Вихід: analysis/u3/*_rules.csv, h11_summary.csv, h13_summary.csv, summary_u3.md.
Запуск: python scripts/ana_u/a44_summary.py   (після a40–a43)
"""

import os, sys, json, numpy as np, pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from au import *


def concl(b, w, need, pos="приріст", neg="погіршення"):
    """Висновок правила «щонайменше need з n»: приріст, погіршення або не встановлено."""
    return pos if b >= need else (neg if w >= need else "не встановлено")


def counts(g, q, mode):
    """Кількість одиниць зі значущим покращенням і погіршенням за узгодженим або буквальним правилом."""
    if mode == "узгоджений":
        b = (g.d > 0) & (g.dm < 0) & (g[q] < 0.05)
        w = (g.d < 0) & (g.dm > 0) & (g[q] < 0.05)
    else:
        b = (g.d > 0) & (g[q] < 0.05)
        w = (g.d < 0) & (g[q] < 0.05)
    return int(b.sum()), int(w.sum())


# ---------------- напрям H6
H6 = pd.read_csv(os.path.join(OUT, "dir_h6.csv"))
for cls in H6.cls.unique():
    k = H6.cls == cls
    H6.loc[k, "q_bh_boot"] = bh(H6.loc[k, "p_boot"].values)
H6.to_csv(os.path.join(OUT, "dir_h6.csv"), index=False)
R6 = []
for (cls, a, h, lab), g in H6.groupby(["cls", "asset", "h", "label"], sort=False):
    need = 4 if cls == "класичні" else 3
    r = dict(
        cls=cls, asset=a, h=h, label=lab, n_models=len(g), n_pos=int((g.d > 0).sum()), median_d=float(g.d.median())
    )
    for tag, q, mode in (
        ("", "q_bh", "узгоджений"),
        ("_literal", "q_bh", "буквальний"),
        ("_boot", "q_bh_boot", "буквальний"),
        ("_dm2h", "q_bh2h", "узгоджений"),
        ("_hln", "q_bh_hln", "узгоджений"),
    ):
        b, w = counts(g, q, mode)
        r.update({f"n_better{tag}": b, f"n_worse{tag}": w, f"conclusion{tag}": concl(b, w, need)})
    R6.append(r)
R6 = pd.DataFrame(R6)
R6.to_csv(os.path.join(OUT, "dir_h6_rules.csv"), index=False)

# ---------------- напрям H8 (класичні; гібридні — описово)
H8 = pd.read_csv(os.path.join(OUT, "dir_h8.csv"))
H8["p_holm_boot"] = H8.groupby(["cls", "asset", "h", "label", "model", "type"]).p_boot.transform(
    lambda s: pd.Series(holm(s.values), index=s.index)
)
H8.to_csv(os.path.join(OUT, "dir_h8.csv"), index=False)
R8 = []
for (a, h, lab, typ, grp), g in H8[H8.cls == "класичні"].groupby(["asset", "h", "label", "type", "group"], sort=False):
    r = dict(asset=a, h=h, label=lab, type=typ, group=grp, n_pos=int((g.d > 0).sum()), median_d=float(g.d.median()))
    for tag, q, mode in (
        ("", "p_holm", "узгоджений"),
        ("_literal", "p_holm", "буквальний"),
        ("_boot", "p_holm_boot", "буквальний"),
    ):
        b, w = counts(g, q, mode)
        r.update(
            {f"n_better{tag}": b, f"n_worse{tag}": w, f"conclusion{tag}": concl(b, w, 4, "внесок є", "група погіршує")}
        )
    R8.append(r)
R8 = pd.DataFrame(R8)
R8.to_csv(os.path.join(OUT, "dir_h8_rules.csv"), index=False)

# ---------------- H11: Вілкоксон за одиницями, Холм по 4 (задача × клас)
D11 = pd.read_csv(os.path.join(OUT, "dir_h11.csv"))
V11 = pd.read_csv(os.path.join(OUT, "vol_h11.csv"))
S11 = []
for task, X, sign in (("напрям", D11, +1), ("волатильність", V11, -1)):
    for cls, g in X.groupby("cls", sort=False):
        w = stats.wilcoxon(g.d.values)
        S11.append(
            dict(
                task=task,
                cls=cls,
                n_units=len(g),
                median_d=float(g.d.median()),
                share_improve=float((np.sign(g.d) == sign).mean()),
                W=float(w.statistic),
                p=float(w.pvalue),
                better_sign=sign,
            )
        )
S11 = pd.DataFrame(S11)
S11["p_holm"] = holm(S11.p.values)
S11["conclusion"] = np.where(
    (np.sign(S11.median_d) == S11.better_sign) & (S11.p_holm < 0.05),
    "перенавчання краще",
    np.where(
        (np.sign(S11.median_d) == -S11.better_sign) & (S11.p_holm < 0.05),
        "перенавчання гірше",
        "різниці не встановлено",
    ),
)
desc = []
for task, X in (("напрям", D11), ("волатильність", V11)):
    for by in ("asset", "h"):
        for (cls, v), g in X.groupby(["cls", by], sort=False):
            desc.append(
                dict(
                    task=task,
                    cls=cls,
                    by=by,
                    value=v,
                    n_units=len(g),
                    median_d=float(g.d.median()),
                    p=float(stats.wilcoxon(g.d.values).pvalue),
                )
            )
S11.to_csv(os.path.join(OUT, "h11_summary.csv"), index=False)
pd.DataFrame(desc).to_csv(os.path.join(OUT, "h11_desc.csv"), index=False)

# ---------------- H13: Пейдж, Холм по 4; кількість висновків «приріст» H6 за горизонтами (основне правило)
D13 = pd.read_csv(os.path.join(OUT, "dir_h13.csv"))
V13 = pd.read_csv(os.path.join(OUT, "vol_h13.csv"))
VS6 = pd.read_csv(os.path.join(OUT, "vol_h6_summary.csv"))
S13 = pd.concat([D13, V13], ignore_index=True)
S13["p_holm"] = holm(S13.p.values)
for i, r in S13.iterrows():
    src = R6[R6.cls == r.cls] if r.task == "напрям" else VS6[VS6.cls == r.cls]
    for h in HS:
        S13.loc[i, f"n_gain_h{h}"] = int((src[src.h == h].conclusion == "приріст").sum())
S13["conclusion"] = np.where(
    S13.p_holm < 0.05,
    np.where(S13.trend == "зростає", "приріст зростає з горизонтом", "приріст спадає з горизонтом"),
    "залежності від горизонту не встановлено",
)
S13.to_csv(os.path.join(OUT, "h13_summary.csv"), index=False)

# ---------------- підсумок
DM_ = pd.read_csv(os.path.join(OUT, "dir_metrics.csv"))
VM = pd.read_csv(os.path.join(OUT, "vol_metrics.csv"))
md = ["# Протокол v3.0 — підсумок аналізу тесту (щорічне перенавчання, якщо не зазначено інше)", ""]


def tab(df, title, nd=3):
    md.extend([f"## {title}", "", df.round(nd).to_markdown(index=False) if len(df) else "_(порожньо)_", ""])


def ptab(df, title, nd=3):
    md.extend([f"## {title}", "", df.round(nd).to_markdown(), ""])


k = (DM_.variant == "wf") & DM_.kind.isin(["ml", "hyb", "ref"]) & (DM_.fs == "TEC")
ptab(
    DM_[k].pivot_table(index=["asset", "label"], columns="h", values="auc", aggfunc="median"),
    "Напрям — медіана ROC-AUC тесту 16 моделей (T + E + C)",
)
ptab(
    DM_[k].pivot_table(index=["asset", "label"], columns="h", values="auc", aggfunc="max"),
    "Напрям — найбільша ROC-AUC тесту серед 16 моделей (T + E + C; без поправки на вибір)",
)
ptab(
    R6.pivot_table(index=["cls", "asset", "label"], columns="h", values="conclusion", aggfunc="first"),
    "H6, напрям — висновок (узгоджене правило)",
)
ptab(R6.pivot_table(index=["cls", "asset", "label"], columns="h", values="median_d"), "H6, напрям — медіана ΔAUC")
tab(
    R6[(R6.conclusion != R6.conclusion_dm2h) | (R6.conclusion != R6.conclusion_hln)][
        ["cls", "asset", "h", "label", "conclusion", "conclusion_dm2h", "conclusion_hln"]
    ],
    "H6, напрям — перевірки розд. 8 (DM 2h, HLN), де висновок змінюється (додаток Е)",
)
VS = pd.read_csv(os.path.join(OUT, "vol_h6_summary.csv"))
ptab(
    VS.pivot_table(index=["cls", "asset"], columns="h", values="conclusion", aggfunc="first"),
    "H6, волатильність — висновок (сім'ї v3.0)",
)
ptab(VS.pivot_table(index=["cls", "asset"], columns="h", values="median_d"), "H6, волатильність — медіана ΔQLIKE")
tab(
    VS[(VS.h <= 21)][["cls", "asset", "h", "conclusion", "conclusion_v2fam"]],
    "H6, волатильність h ≤ 21 — сім'ї v3.0 і v2.0",
)
H12 = pd.read_csv(os.path.join(OUT, "vol_h12_summary.csv"))
ptab(
    H12.pivot_table(index=["base", "cls", "asset"], columns="h", values="conclusion", aggfunc="first"),
    "H12 — моделі з T + E проти баз (Холм по 11)",
)
tab(S11, "H11 — перенавчання проти статичної моделі (Холм по 4)", 4)
tab(S13, "H13 — залежність приросту від горизонту (Пейдж, Холм по 4)", 4)
ptab(
    R8[R8.conclusion != "не встановлено"].set_index(["asset", "h", "label", "type", "group"])[
        ["n_better", "n_worse", "median_d", "conclusion"]
    ],
    "H8, напрям, класичні — групи з висновком (узгоджене правило)",
)
V8 = pd.read_csv(os.path.join(OUT, "vol_h8_summary.csv"))
tab(V8[V8.conclusion != "не встановлено"], "H8, волатильність, класичні — групи з висновком")
tab(
    pd.read_csv(os.path.join(OUT, "dir_h9_pairs.csv"))[
        [
            "asset",
            "h",
            "label",
            "best_ml",
            "best_hyb",
            "best_ref",
            "d_ml",
            "d_dl",
            "dd",
            "dd_lo",
            "dd_hi",
            "auc_ml",
            "auc_hyb",
            "hyb_vs_ml_lo",
            "hyb_vs_ml_hi",
            "auc_ref",
        ]
    ],
    "H9, напрям — найкращі за валідацією (T + E + C)",
)
ptab(
    pd.read_csv(os.path.join(OUT, "dir_h9_ranks.csv"), index_col=0),
    "H9, напрям — середні ранги 16 моделей (45 наборів)",
    2,
)
tab(
    pd.read_csv(os.path.join(OUT, "vol_h9_pairs.csv"))[
        [
            "asset",
            "h",
            "best_ml",
            "best_hyb",
            "best_ref",
            "d_ml",
            "d_dl",
            "dd",
            "dd_lo",
            "dd_hi",
            "q_ml",
            "q_hyb",
            "q_ref",
        ]
    ],
    "H9, волатильність — найкращі за валідацією (T + E + C)",
)
ptab(
    pd.read_csv(os.path.join(OUT, "vol_h9_ranks.csv"), index_col=0),
    "H9, волатильність — середні ранги 21 прогнозу (15 наборів)",
    2,
)
ptab(
    VM[(VM.variant == "wf") & VM.kind.isin(["base", "ml", "hyb", "ref"]) & VM.fs.isin(["", "TEC"])].pivot_table(
        index=["kind", "model"], columns=["asset", "h"], values="qlike"
    ),
    "Волатильність — QLIKE тесту (T + E + C; бази)",
)
MCd = pd.read_csv(os.path.join(OUT, "dir_mcs.csv"))
MCv = pd.read_csv(os.path.join(OUT, "vol_mcs.csv"))
tab(
    MCv[MCv.in_mcs].groupby(["asset", "h"]).model.apply(lambda s: ", ".join(s)).reset_index(),
    "MCS волатильності (α = 0,10)",
)
tab(
    MCd.groupby(["asset", "h", "label"]).in_mcs.sum().reset_index(name="n_in_mcs_of_27"),
    "MCS напряму — кількість моделей у множині (з 27)",
)
H10 = pd.read_csv(os.path.join(OUT, "dir_h10.csv"))
tab(H10[H10.fs == "TEC"], "H10 — розмітка (T + E + C; Вілкоксон, Холм по 3)")
E = pd.read_csv(os.path.join(OUT, "econ_dir.csv"))
ke = (E["mode"] == "long") & (E.cost_mult == 1.0) & (E.h == 14)
tab(
    E[ke][["asset", "label", "strategy", "ann_ret", "ann_vol", "sharpe", "mdd", "in_mkt", "turnover"]],
    "Економіка напряму, h = 14, «довга / поза ринком», витрати 1×",
)
tab(pd.read_csv(os.path.join(OUT, "pbo_dir.csv")), "PBO і V[SR], напрям")
tab(pd.read_csv(os.path.join(OUT, "pbo_vol.csv")), "PBO і V[SR], волатильність")
EV = pd.read_csv(os.path.join(OUT, "econ_vol.csv"))
tab(
    EV[(EV.cost_mult == 1.0)][["asset", "h", "strategy", "ann_ret", "ann_vol", "sharpe", "mdd", "mean_w", "turnover"]],
    "Управління волатильністю, витрати 1×",
)
tab(pd.read_csv(os.path.join(OUT, "dsr_vol.csv")), "DSR, волатильність")
tab(pd.read_csv(os.path.join(OUT, "dsr_dir.csv")).query("h == 14"), "DSR, напрям, h = 14")
open(os.path.join(OUT, "summary_u3.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
pd.set_option("display.width", 250)
print(S11.round(4).to_string())
print(
    S13[["task", "cls", "L", "p", "p_holm", "trend", "conclusion"] + [f"n_gain_h{h}" for h in HS]].round(4).to_string()
)
print(
    R6[R6.conclusion != "не встановлено"][
        ["cls", "asset", "h", "label", "n_better", "n_worse", "conclusion", "conclusion_dm2h", "conclusion_hln"]
    ].to_string()
)
print(
    R8[R8.conclusion != "не встановлено"][
        ["asset", "h", "label", "type", "group", "n_better", "n_worse", "conclusion"]
    ].to_string()
)
