"""Стан розрахунку за протоколом v3.0 на ПК: скільки одиниць і навчань завершено в кожній частині, помилки, режим.

Лише читає results/u3; нічого не обчислює.
Запуск: python scripts/uni/u_status.py
"""

import os, sys, glob, json

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import uni as U
from wf import blocks

R = os.path.join(U.ROOT, "results", "u3")
REG = U.regime_u()
AS = ["SPX", "BTC", "BRENT"]
NB = {a: len(blocks(a)) for a in AS}
HD = list(U.HS_U)
HV = [42, 63]
LB = list(U.LABEL_KINDS)
MLD = ["LR", "Ridge", "SGD", "kNN", "RF", "GP", "HGB"]
MLV = ["Lasso", "Ridge", "SGD", "kNN", "RF", "GP"]  # HGB — доповнення № 1
HYB = ["LSTMFCN", "GRUFCN", "MACNN", "TapNet"]
REF = ["FCN", "ResNet", "InceptionTime", "RNN", "GRU"]
ABL = [f"TE+{f}" for f in ("ENT", "MF", "RQA", "NVG")] + [f"TEC-{f}" for f in ("ENT", "MF", "RQA", "NVG")] + ["TE"]


def n(p):
    return len(glob.glob(os.path.join(R, p)))


def nd(pats):
    k = other = 0
    for p in pats:
        for f in glob.glob(os.path.join(R, p)):
            k += 1
            try:
                j = json.load(open(f, encoding="utf-8"))
                other += (j.get("regime") != REG) or bool(j.get("folds_only"))
            except Exception:
                other += 1
    return k, other


rows = []


def add(name, got, exp, other=0):
    rows.append((name, got, exp, other))


keys_d = [f"{l}_h{h}" for l in LB for h in HD]
keys_v = [f"h{h}" for h in HV]
k, o = nd([f"ml/dir/*/{kk}/{fs}/{m}/done.json" for kk in keys_d for fs in ("TE", "TEC") for m in MLD])
add("Напрям, класичні (7): T + E, T + E + C", k, 630, o)
k, o = nd([f"ml/dir/*/{kk}/{fs}/{m}_fixTEC/done.json" for kk in keys_d for fs in ABL for m in MLD])
add("Напрям, класичні: абляція H8", k, 2835, o)
k, o = nd([f"base/*/{kk}/*/done.json" for kk in keys_v])
add("Волатильність h = 42, 63: бази", k, 30, o)
k, o = nd([f"ml/vol/*/{kk}/{fs}/{m}/done.json" for kk in keys_v for fs in ("TE", "TEC") for m in MLV])
add("Волатильність h = 42, 63: 6 класичних v2.0", k, 72, o)
k, o = nd([f"ml/vol/*/{kk}/{fs}/{m}_fixTEC/done.json" for kk in keys_v for fs in ABL for m in MLV])
add("Волатильність h = 42, 63: абляція 6 класичних", k, 324, o)
k, o = nd([f"ml/vol/*/h{h}/{fs}/HGB/done.json" for h in HD for fs in ("TE", "TEC")])
add("Волатильність, градієнтний бустинг (5 горизонтів)", k, 30, o)
k, o = nd([f"ml/vol/*/h{h}/{fs}/HGB_fixTEC/done.json" for h in HD for fs in ABL])
add("Волатильність, градієнтний бустинг: абляція", k, 135, o)
for task, keys, nk in (("dir", keys_d, len(keys_d)), ("vol", keys_v, len(keys_v))):
    tn = "Напрям" if task == "dir" else "Волатильність h = 42, 63"
    for nm, archs, fss in (("гібридні", HYB, ("TE", "TEC")), ("еталонні", REF, ("TEC",))):
        u = len(archs) * len(fss) * len(AS) * nk
        add(
            f"{tn}, {nm}: налаштування (навчань)",
            sum(
                n(f"dl/{task}/*/{kk}/{fs}/{ar}/cfg[0-3]_fold[1-5]_s0.parquet")
                for kk in keys
                for fs in fss
                for ar in archs
            ),
            u * 20,
        )
        k, o = nd([f"dl/{task}/*/{kk}/{fs}/{ar}/best.json" for kk in keys for fs in fss for ar in archs])
        add(f"{tn}, {nm}: вибір конфігурації (одиниць)", k, u, o)
        add(
            f"{tn}, {nm}: остаточні (навчань)",
            sum(
                n(f"dl/{task}/{a}/{kk}/{fs}/{ar}/cfg[0-3]_b*_s[0-2].parquet")
                for a in AS
                for kk in keys
                for fs in fss
                for ar in archs
            ),
            3 * sum(NB.values()) * len(archs) * len(fss) * nk,
        )
add(
    "Напрям, гібридні: абляція H8 (навчань)",
    sum(
        n(f"dl/dir/{a}/{l}_h14/{fs}/*_fixTEC/cfg*_*_s*.parquet")
        - n(f"dl/dir/{a}/{l}_h14/{fs}/*_fixTEC/cfg*_static_s*.parquet")
        for a in AS
        for l in LB
        for fs in ABL
    ),
    len(LB) * len(ABL) * sum(5 + 3 * NB[a] for a in AS),
)
print(f"Режим: {REG}")
w = max(len(r[0]) for r in rows)
for name, got, exp, other in rows:
    st = "готово" if got >= exp else ("—" if got == 0 else "триває")
    print(f"{name:<{w}}  {got:>6} / {exp:<6} {st}" + (f"  (іншого режиму: {other})" if other else ""))
for e in sorted(glob.glob(os.path.join(R, "**", "errors.txt"), recursive=True)):
    print(f"УВАГА: є помилки — {os.path.relpath(e, U.ROOT)}")
