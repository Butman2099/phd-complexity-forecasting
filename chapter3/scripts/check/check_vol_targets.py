"""Протокол v2.0: перевірка цілей і метрик прогнозу волатильності (лише рядки до тесту).

  1. RV^(h) і ln RV (3.10) — ручний перерахунок у випадкових рядках; ціль рядка t використовує лише r_{t+1..t+h};
  2. регресори HAR у рядку t залежать лише від доходностей до t (перерахунок з обрізаного ряду);
  3. QLIKE на синтетичних даних мінімальна за правильної дисперсії; поправка exp(ŷ + s²/2) (3.11) знижує QLIKE
     логнормальної цілі;
  4. Мінсер–Зарновіц: для незміщеного прогнозу H0 відхиляється не частіше за рівень тесту, для зміщеного — відхиляється;
  5. DM: для однакових прогнозів p розподілене приблизно рівномірно.
Запуск: python scripts/check/check_vol_targets.py
"""

import os, sys, numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "vol"))
import targets as T, volm as V
from wfv import test_start

ok = True


def check(cond, msg):
    """Запис результату перевірки."""
    global ok
    print(("OK   " if cond else "ПОМИЛКА ") + msg)
    ok &= bool(cond)


rng = np.random.default_rng(0)
for a in ("SPX", "BTC", "BRENT"):
    r = T.returns(a)
    ts = test_start(a)
    for h in T.HS:
        y, rv = T.target(a, h)
        rows = rng.integers(0, ts - h, 200)
        man = np.array([np.mean(r[t + 1 : t + 1 + h] ** 2) for t in rows])
        check(
            np.allclose(man, rv[rows], rtol=1e-12, atol=0) and np.allclose(np.log(man), y[rows]),
            f"{a} h={h}: RV і ln RV = ручний перерахунок",
        )
        check(np.isfinite(y[: ts - h]).all(), f"{a} h={h}: ціль визначена для всіх рядків до тесту (RV > 0)")
        check(np.isnan(y[-h:]).all() and np.isfinite(y[-h - 1]), f"{a} h={h}: останні h рядків без цілі")
    # HAR: залежність лише від минулого
    fl = T.r2_floor(a, np.arange(0, ts - 301))
    Hm = T.har_matrix(a, fl)
    for t in rng.integers(30, ts, 50):
        rr = r[: t + 1]
        x = rr**2
        man = [np.log(max(x[-1], fl)), np.log(x[-5:].mean()), np.log(x[-21:].mean())]
        if not np.allclose(man, Hm[t], rtol=1e-12):
            check(False, f"{a}: HAR у рядку {t}")
            break
    else:
        check(True, f"{a}: регресори HAR у рядку t = формули з r_0…r_t (50 рядків)")
    check(np.isfinite(Hm[20:ts]).all(), f"{a}: регресори HAR скінченні з рядка 20 (нижня межа r² = {fl:.2e})")
# валідаційні відрізки: цілі рядків оцінювання не використовують доходностей тесту (5-й відрізок обрізано на 21 рядок)
from wfv import parts_v

for a in ("SPX", "BTC", "BRENT"):
    ts = test_start(a)
    P = parts_v(a, folds_only=True)
    n5 = len(P[-1][2])
    check(
        all(ev[-1] + T.H_MAX < ts for n, tr, ev in P) and n5 == {"SPX": 229, "BTC": 162, "BRENT": 229}[a],
        f"{a}: цілі валідаційних рядків не заходять у тест (5-й відрізок — {n5} рядків)",
    )
# Паркінсон (BTC)
pk = T.parkinson_daily("BTC")
yp, rvp = T.target("BTC", 14, "pk")
ts = test_start("BTC")
check(np.isfinite(yp[: ts - 14]).all(), "BTC: ціль Паркінсона визначена до тесту")
c = np.corrcoef(yp[300 : ts - 14], T.target("BTC", 14)[0][300 : ts - 14])[0, 1]
check(c > 0.7, f"BTC: кореляція ln RV за Паркінсоном і за закриттям (h = 14) = {c:.3f}")

# синтетика: QLIKE, поправка, MZ, DM
n = 20000
s2 = np.exp(rng.normal(-9, 0.8, n))
rvp = s2 * rng.chisquare(5, n) / 5  # незміщений шумний замінник
cs = [0.7, 0.85, 1.0, 1.15, 1.3]
q = [V.qlike(rvp, c * s2) for c in cs]
check(int(np.argmin(q)) == 2, f"QLIKE мінімальна за правильної дисперсії: {np.round(q, 4).tolist()}")
mu = rng.normal(-9, 0.8, n)
sd = 0.6
yl = mu + rng.normal(0, sd, n)
rvl = np.exp(yl)
check(
    V.qlike(rvl, T.to_var(mu, sd**2)) < V.qlike(rvl, np.exp(mu)),
    "поправка exp(ŷ + s²/2) знижує QLIKE логнормальної цілі",
)
rej_u, rej_b = 0, 0
for k in range(200):
    s = np.exp(rng.normal(-9, 0.8, 1000))
    rr = s * rng.chisquare(5, 1000) / 5
    rej_u += V.mincer_zarnowitz(rr, s, 4)["p"] < 0.05
    rej_b += V.mincer_zarnowitz(rr, 1.4 * s, 4)["p"] < 0.05
check(
    rej_u / 200 < 0.12 and rej_b / 200 > 0.8,
    f"MZ: відхилення H0 для незміщеного {rej_u / 200:.2f}, зміщеного ×1,4 {rej_b / 200:.2f}",
)
ps = []
for k in range(300):
    l = rng.standard_normal(500)
    ps.append(V.dm(l + rng.standard_normal(500), l + rng.standard_normal(500), 4)["p"])
check(0.02 < np.mean(np.array(ps) < 0.05) < 0.10, f"DM: частка p < 0,05 за H0 = {np.mean(np.array(ps) < 0.05):.3f}")
print("ПІДСУМОК:", "OK" if ok else "Є ПОМИЛКИ")
sys.exit(0 if ok else 1)
