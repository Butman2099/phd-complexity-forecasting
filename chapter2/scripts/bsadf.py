"""Тест вибухового зростання перед піком: послідовність BSADF (Phillips, Shi, Yu, 2015; Phillips, Wu, Yu, 2011)
з критичним значенням за диким бутстрепом, що зберігає гетероскедастичність (підрозділ 2.1, формула (2.5)).

ADF без лагів: Δy_t = a + ρ·y_{t−1} + e_t на відрізку [r1; r2]; статистика ρ̂ / se(ρ̂).
BSADF(r2) = max_{r1 ≤ r2 − w0} ADF(r1, r2), w0 = ⌊(0,01 + 1,8/√M)·M⌋.
Для події: M рядків до піку включно; статистика S = max BSADF(r2) за K останніми кінцевими точками;
нуль — випадкове блукання з приростами ε̂_t·η_t (η — множники Радемахера), B повторень.
Запуск як скрипта (python scripts/bsadf.py) — розмір і потужність тесту на модельованих рядах (підрозділ 2.1:
частка хибних відхилень 5 %, потужність щодо експоненційної бульбашки 100 %).
"""

import numpy as np


def _bsadf_last(y, w0, K, drift=False):
    """BSADF для останніх K кінцевих точок ряду y (1D). Повертає масив довжини K
    (за drift=True — також середній приріст на відрізку, де досягнуто максимуму)."""
    X = y[:-1]
    Y = np.diff(y)
    m = len(Y)
    # префіксні суми (з нулем на початку)
    c = lambda v: np.concatenate([[0.0], np.cumsum(v)])
    SX, SY, SXX, SYY, SXY = c(X), c(Y), c(X * X), c(Y * Y), c(X * Y)
    out = np.empty(K)
    dr = np.empty(K)
    for k, e in enumerate(range(m - K + 1, m + 1)):  # e — кінець (не включно) у масиві приростів
        s = np.arange(0, e - w0 + 1)  # початки
        n = e - s
        sx = SX[e] - SX[s]
        sy = SY[e] - SY[s]
        sxx = SXX[e] - SXX[s] - sx * sx / n
        sxy = SXY[e] - SXY[s] - sx * sy / n
        syy = SYY[e] - SYY[s] - sy * sy / n
        rho = sxy / sxx
        rss = np.maximum(syy - rho * sxy, 1e-300)
        se = np.sqrt(rss / (n - 2) / sxx)
        t = rho / se
        j = int(np.argmax(t))
        out[k] = t[j]
        dr[k] = sy[j] / n[j]
    return (out, dr) if drift else out


def explosive_test(logp, K=20, B=499, seed=0):
    """logp — лог-ціни M рядків до початку падіння включно. Повертає (S, cv95, p, середній приріст на відрізку
    максимуму)."""
    y = np.asarray(logp, float)
    M = len(y)
    w0 = int(np.floor((0.01 + 1.8 / np.sqrt(M)) * M))
    st, dr = _bsadf_last(y, w0, K, drift=True)
    S = st.max()
    D = dr[int(np.argmax(st))]
    d = np.diff(y)
    e = d - d.mean()
    rng = np.random.default_rng(seed)
    Sb = np.empty(B)
    for b in range(B):
        eta = rng.choice([-1.0, 1.0], size=len(e))
        yb = np.concatenate([[y[0]], y[0] + np.cumsum(e * eta)])
        Sb[b] = _bsadf_last(yb, w0, K).max()
    cv = np.quantile(Sb, 0.95)
    p = (1 + np.sum(Sb >= S)) / (B + 1)
    return float(S), float(cv), float(p), float(D)


if __name__ == '__main__':
    rng = np.random.default_rng(1)
    # контроль розміру: випадкове блукання з GARCH-подібною волатильністю
    rej = 0
    for i in range(100):
        sig = np.exp(np.cumsum(0.05 * rng.standard_normal(500)))
        y = np.cumsum(0.01 * sig / sig.mean() * rng.standard_normal(500))
        S, cv, p, D = explosive_test(y, B=199, seed=i)
        rej += p < 0.05
    print('розмір (RW, номінал 5 %):', rej, '%')
    # потужність: експоненційна бульбашка в останніх 100 точках
    pw = 0
    for i in range(50):
        y = np.cumsum(0.01 * rng.standard_normal(500))
        y[400:] += np.cumsum(0.004 * np.arange(1, 101) / 50)
        S, cv, p, D = explosive_test(y, B=199, seed=i)
        pw += p < 0.05
    print('потужність (бульбашка):', 2 * pw, '%')
