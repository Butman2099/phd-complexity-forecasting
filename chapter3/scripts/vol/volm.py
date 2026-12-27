"""Метрики прогнозу волатильності (підрозділ 3.1, формули (3.28)–(3.31)): QLIKE (основна; Patton, 2011), MSE на ln RV,
регресія Мінсера–Зарновіца з HAC-тестом Вальда, тест Дібольда–Маріано (HAC, лаг h − 1).

Усі функції пропускають дні з невизначеною ціллю (NaN; останні h рядків вибірки).
"""

import numpy as np
from scipy import stats


def _ok(*xs):
    """Маска днів, на яких усі масиви скінченні."""
    m = np.ones(len(xs[0]), bool)
    for x in xs:
        m &= np.isfinite(np.asarray(x, float))
    return m


def qlike_series(rv, s2):
    """L = σ²/σ̂² − ln(σ²/σ̂²) − 1 по днях (σ² = RV — замінник; σ̂² > 0)."""
    rv = np.asarray(rv, float)
    s2 = np.asarray(s2, float)
    q = rv / s2
    return q - np.log(q) - 1.0


def qlike(rv, s2):
    """Середня QLIKE за днями з визначеною ціллю; якщо σ̂² на такому дні нечислова або ≤ 0 — +inf (прогноз непридатний,
    день не відкидається)."""
    rv = np.asarray(rv, float)
    s2 = np.asarray(s2, float)
    m = np.isfinite(rv)
    if not (np.isfinite(s2[m]).all() and (s2[m] > 0).all()):
        return float("inf")
    return float(np.mean(qlike_series(rv[m], s2[m])))


def mse_log(y, yhat):
    """Середньоквадратична помилка прогнозу ln RV (формула (3.28))."""
    m = _ok(y, yhat)
    return float(np.mean((np.asarray(y, float)[m] - np.asarray(yhat, float)[m]) ** 2))


def hac_cov(Xm, e, lag):
    """Коваріація МНК-оцінок Ньюї–Веста (ваги Бартлетта)."""
    n = len(e)
    Z = Xm * e[:, None]
    S = Z.T @ Z / n
    for k in range(1, lag + 1):
        G = Z[k:].T @ Z[:-k] / n
        S += (1 - k / (lag + 1)) * (G + G.T)
    Q = np.linalg.inv(Xm.T @ Xm / n)
    return Q @ S @ Q / n


def mincer_zarnowitz(target, forecast, lag):
    """target = a + b · forecast + e; повертає a, b, R², статистику Вальда (HAC) для H0: a = 0, b = 1 і її p (χ², 2 ст.
    св.). Рівнева форма: target = RV, forecast = σ̂²; логарифмічна: target = ln RV, forecast = ŷ (або ln σ̂²)."""
    t = np.asarray(target, float)
    f = np.asarray(forecast, float)
    m = _ok(t, f)
    t, f = t[m], f[m]
    Xm = np.column_stack([np.ones(len(f)), f])
    beta, *_ = np.linalg.lstsq(Xm, t, rcond=None)
    e = t - Xm @ beta
    r2 = 1 - e.var() / t.var()
    V = hac_cov(Xm, e, lag)
    dlt = beta - np.array([0.0, 1.0])
    W = float(dlt @ np.linalg.solve(V, dlt))
    return dict(a=float(beta[0]), b=float(beta[1]), r2=float(r2), wald=W, p=float(stats.chi2.sf(W, 2)), n=int(m.sum()))


def dm(l1, l0, lag):
    """d = l1 − l0 (втрати моделі 1 мінус моделі 0); DM < 0 — модель 1 точніша. HAC Ньюї–Веста (Бартлетт, лаг h − 1)."""
    l1 = np.asarray(l1, float)
    l0 = np.asarray(l0, float)
    m = _ok(l1, l0)
    d = l1[m] - l0[m]
    n = len(d)
    dc = d - d.mean()
    g = [np.dot(dc[k:], dc[: n - k]) / n for k in range(lag + 1)]
    v = g[0] + 2 * sum((1 - k / (lag + 1)) * g[k] for k in range(1, lag + 1))
    st = d.mean() / np.sqrt(max(v, 1e-18) / n)
    return dict(stat=float(st), p=float(2 * stats.norm.sf(abs(st))), mean_diff=float(d.mean()), n=n)
