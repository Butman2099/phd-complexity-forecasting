"""Стан розрахунку за протоколом v2.0 на ПК: скільки одиниць і навчань завершено в кожній частині, помилки, режим.

Лише читає results/vol_*; нічого не обчислює.
Запуск: python scripts/vol/vol_status.py
"""

import os, sys, glob, json

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from targets import ROOT
from wfv import regime

sys.path.insert(0, os.path.join(os.path.dirname(HERE), "exp_d"))
from wf import blocks

R = os.path.join(ROOT, "results")
REG = regime()
AS = ["SPX", "BTC", "BRENT"]
HS = [5, 14, 21]
NB = {a: len(blocks(a)) for a in AS}
ML = ["Lasso", "Ridge", "SGD", "kNN", "RF", "GP"]
HYB = ["LSTMFCN", "GRUFCN", "MACNN", "TapNet"]
REF = ["FCN", "ResNet", "InceptionTime", "RNN", "GRU"]
ABL = [f"TE+{f}" for f in ("ENT", "MF", "RQA", "NVG")] + [f"TEC-{f}" for f in ("ENT", "MF", "RQA", "NVG")] + ["TE"]


def n(p):
    return len(glob.glob(os.path.join(R, p)))


def nd(paths):
    """Кількість done.json / best.json і з них — іншого режиму."""
    k = other = 0
    for p in paths:
        for f in glob.glob(os.path.join(R, p)):
            k += 1
            try:
                other += json.load(open(f, encoding="utf-8")).get("regime") != REG
            except Exception:
                other += 1
    return k, other


rows = []


def add(name, got, exp, other=0):
    rows.append((name, got, exp, other))


k, o = nd(["vol_base/*/h*/*/done.json"])
add("Бази (5 × 3 × 3)", k, 45, o)
k, o = nd([f"vol_ml/*/h*/{fs}/{m}/done.json" for fs in ("TE", "TEC") for m in ML])
add("Класичні: T + E, T + E + C", k, 108, o)
k, o = nd([f"vol_ml/*/h*/{fs}/{m}_fixTEC/done.json" for fs in ABL for m in ML])
add("Класичні: абляція H8", k, 486, o)
for nm, archs, fss in (("Гібридні", HYB, ("TE", "TEC")), ("Еталонні глибинні", REF, ("TEC",))):
    u = len(archs) * len(fss) * len(AS) * len(HS)
    add(
        f"{nm}: налаштування (навчань)",
        sum(n(f"vol_dl/*/h*/{fs}/{ar}/cfg[0-3]_fold[1-5]_s0.parquet") for fs in fss for ar in archs),
        u * 20,
    )
    k, o = nd([f"vol_dl/*/h*/{fs}/{ar}/best.json" for fs in fss for ar in archs])
    add(f"{nm}: вибір конфігурації (одиниць)", k, u, o)
    add(
        f"{nm}: остаточні (навчань)",
        sum(n(f"vol_dl/{a}/h*/{fs}/{ar}/cfg[0-3]_b*_s[0-2].parquet") for a in AS for fs in fss for ar in archs),
        3 * sum(NB.values()) * len(archs) * len(fss) * len(HS),
    )
add(
    "Гібридні: абляція H8 (навчань)",
    sum(
        n(f"vol_dl/{a}/h14/{fs}/*_fixTEC/cfg*_*_s*.parquet") - n(f"vol_dl/{a}/h14/{fs}/*_fixTEC/cfg*_static_s*.parquet")
        for a in AS
        for fs in ABL
    ),
    len(ABL) * sum(5 + 3 * NB[a] for a in AS),
)
k, o = nd(["vol_base_pk/BTC/pk_h*/HAR/done.json"])
add("Паркінсон: HAR", k, 3, o)
k, o = nd(["vol_ml_pk/BTC/pk_h*/TEC/*/done.json"])
add("Паркінсон: найкраща класична", k, 3, o)
print(f"Режим: {REG}")
w = max(len(r[0]) for r in rows)
for name, got, exp, other in rows:
    st = "готово" if got >= exp else ("—" if got == 0 else "триває")
    print(f"{name:<{w}}  {got:>5} / {exp:<5} {st}" + (f"  (іншого режиму: {other})" if other else ""))
for e in sorted(glob.glob(os.path.join(R, "vol_*", "errors.txt"))):
    print(f"УВАГА: є помилки — {os.path.relpath(e, ROOT)}")
