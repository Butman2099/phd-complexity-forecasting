"""Протокол v3.0 — аналіз, крок 6: перевірка з альтернативним замінником дисперсії (оцінка Паркінсона) для BTC-USD.

Дисертація: формула (3.12), підрозділ 3.3 (висновок щодо H12 не залежить від замінника дисперсії), табл. Е.7 додатка Е.
Описова перевірка поза сім'ями поправок, h = 5, 14, 21 (прогнози протоколу v2.0): найкраща за валідацією класична модель
(T + E + C) порівнюється з HAR за QLIKE, коли ціль і втрата побудовані за оцінкою Паркінсона (results/vol_ml_pk,
results/vol_base_pk; розрахунок — vol/pk_select.py), і за основною ціллю (results/vol_ml, results/vol_base).
Різниця QLIKE моделі і HAR на тих самих днях тесту (щорічне перенавчання): 95 % ДІ стаціонарного блокового бутстрепу
днів (2 000 повторень, середній блок 20 днів, зерно 0 — як в аналізі протоколу v2.0) і тест Дібольда–Маріано (HAC, лаг h
− 1). Вихід: analysis/u3/pk.csv (h, модель, QLIKE моделі і HAR, різниця з ДІ, p DM — за Паркінсоном; різниця і p DM — за
закриттям). Запуск: python scripts/ana_u/a45_parkinson.py
"""

import os, sys, json, numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import au
from au import RES, OUT, VCOLS, check_rows
from ana import stat_boot_idx
import volm as V


def pk_series(kind, h, m):
    """(row, y, rv, yhat, sig2) прогнозу тесту з ціллю Паркінсона: kind = 'ml' (класична модель m) або 'base' (HAR)."""
    d = (
        os.path.join(RES, "vol_ml_pk", "BTC", f"pk_h{h}", "TEC", m)
        if kind == "ml"
        else os.path.join(RES, "vol_base_pk", "BTC", f"pk_h{h}", "HAR")
    )
    t = pd.read_parquet(os.path.join(d, "test_wf.parquet"), columns=VCOLS)
    check_rows("BTC", h, t.row.values)
    return tuple(t[c].values for c in VCOLS)


def losses(s):
    """Денні втрати QLIKE на днях з визначеною ціллю: (row, втрата)."""
    r, y, rv, yhat, s2 = s
    m = np.isfinite(rv)
    return r[m], V.qlike_series(rv[m], s2[m])


def compare(s1, s0, h):
    """QLIKE(s1) − QLIKE(s0) на тих самих днях: середні, різниця з 95 % ДІ бутстрепу, DM (лаг h − 1)."""
    r1, l1 = losses(s1)
    r0, l0 = losses(s0)
    assert np.array_equal(r1, r0)
    d = l1 - l0
    bm = d[stat_boot_idx(len(d), 2000, 20, 0)].mean(1)
    lo, hi = np.percentile(bm, [2.5, 97.5])
    dm = V.dm(l1, l0, h - 1)
    return dict(
        q1=float(l1.mean()), q0=float(l0.mean()), dq=float(d.mean()), ci_lo=float(lo), ci_hi=float(hi), p_dm=dm["p"]
    )


choice = json.load(open(os.path.join(RES, "vol_ml_pk", "pk_choice.json"), encoding="utf-8"))["choice"]
PK = []
for h in (5, 14, 21):
    m = choice[str(h)]["model"]
    c = compare(pk_series("ml", h, m), pk_series("base", h, m), h)
    cc = compare(au.vol_ml("BTC", h, "TEC", m), au.vol_base("BTC", h, "HAR"), h)
    PK.append(
        dict(
            h=h,
            model=m,
            q_model_pk=c["q1"],
            q_har_pk=c["q0"],
            dq_pk=c["dq"],
            ci_lo_pk=c["ci_lo"],
            ci_hi_pk=c["ci_hi"],
            p_dm_pk=c["p_dm"],
            dq_cc=cc["dq"],
            p_dm_cc=cc["p_dm"],
        )
    )
PK = pd.DataFrame(PK)
PK.to_csv(os.path.join(OUT, "pk.csv"), index=False)
print(PK.round(4).to_string(index=False))
