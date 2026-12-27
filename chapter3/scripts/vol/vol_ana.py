"""Спільні функції аналізу прогнозу волатильності (підрозділ 3.1, формули (3.32), (3.36)).

Множина найкращих моделей (MCS; Hansen, Lunde, Nason, 2011; статистика T_max, правило вилучення e_max, α = 0,10)
за стаціонарним блоковим бутстрепом днів; цільове управління волатильністю (Moreira, Muir, 2017): w_t = min(1, σ*/σ̂_t),
σ̂_t = √σ̂²_t, σ* — медіана √RV^(h) навчальної частини статичної моделі; перерахунок щодня, витрати 5 / 10 / 5 б. п. ×
|Δw|, дохідність t → t + 1. Усі статистики — лише на днях з визначеною ціллю (метрики) або з визначеною дохідністю
t → t + 1 (економіка).
"""

import os, sys, numpy as np, pandas as pd
from functools import lru_cache

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "exp"))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "exp_d"))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "ana"))
sys.path.insert(0, HERE)
import targets as T, volm as V

COST = {"SPX": 5e-4, "BTC": 1e-3, "BRENT": 5e-4}
PER = {"SPX": 252, "BTC": 365, "BRENT": 252}


# ---------------- порівняння двох прогнозів
def stat_boot_idx(n, B=2000, mean_block=20, seed=0):
    """Індекси стаціонарного блокового бутстрепу (ana.stat_boot_idx)."""
    from ana import stat_boot_idx as sb

    return sb(n, B, mean_block, seed)


def boot_mean_diff(d, B=2000, mean_block=20, seed=0):
    """95 % ДІ середнього d (процентильний) і двобічне p для H0: E d = 0 — стаціонарний блоковий бутстреп днів."""
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    n = len(d)
    idx = stat_boot_idx(n, B, mean_block, seed)
    bm = d[idx].mean(1)
    lo, hi = np.percentile(bm, [2.5, 97.5])
    p = 2 * min((bm <= 0).mean(), (bm >= 0).mean())
    p = min(1.0, max(p, 1.0 / B))
    return float(d.mean()), float(lo), float(hi), float(p)


def compare(rv, s2_1, s2_0, h, seed=0):
    """ΔQLIKE = QLIKE(1) − QLIKE(0) (< 0 — прогноз 1 точніший): середнє, 95 % ДІ, p бутстрепу, DM (HAC, лаг h − 1)."""
    m = np.isfinite(rv) & np.isfinite(s2_1) & np.isfinite(s2_0)
    l1 = V.qlike_series(rv[m], s2_1[m])
    l0 = V.qlike_series(rv[m], s2_0[m])
    est, lo, hi, pb = boot_mean_diff(l1 - l0, seed=seed)
    dm = V.dm(l1, l0, h - 1)
    return dict(dq=est, ci_lo=lo, ci_hi=hi, p_boot=pb, dm_stat=dm["stat"], p_dm=dm["p"], n=int(m.sum()))


# ---------------- MCS
def mcs(Lmat, names=None, alpha=0.10, B=2000, mean_block=20, seed=0):
    """Множина найкращих моделей: Lmat — n × m матриця втрат (дні × моделі). Статистика T_max = max_i t_i,
    t_i = d̄_i. / √var̂(d̄_i.), d_i. = L_i − середнє втрат моделей множини; дисперсія і розподіл — стаціонарним
    бутстрепом днів;
    p-значення MCS — накопичений максимум p під час вилучень (останній модель — 1). Повертає DataFrame: модель, p_MCS, у
                     множині, порядок.
    """
    L = np.asarray(Lmat, float)
    L = L[np.isfinite(L).all(1)]
    n, m = L.shape
    names = names or [str(i) for i in range(m)]
    idx = stat_boot_idx(n, B, mean_block, seed)
    W = np.zeros((B, n), np.float64)
    np.add.at(W, (np.repeat(np.arange(B), n), idx.ravel()), 1.0)
    W /= n
    Lbar = L.mean(0)
    Lb = W @ L  # B × m — середні втрати бутстреп-вибірок
    alive = list(range(m))
    pv = np.zeros(m)
    order = np.zeros(m, int)
    p_run = 0.0
    k_el = 0
    while len(alive) > 1:
        M = np.array(alive)
        dbar = Lbar[M] - Lbar[M].mean()
        dB = Lb[:, M] - Lb[:, M].mean(1, keepdims=True)
        se = np.sqrt(np.maximum(((dB - dbar) ** 2).mean(0), 1e-300))
        t = dbar / se
        Tmax = t.max()
        TB = ((dB - dbar) / se).max(1)
        p = float((TB >= Tmax).mean())
        p_run = max(p_run, p)
        j = int(M[np.argmax(t)])
        pv[j] = p_run
        k_el += 1
        order[j] = k_el
        alive.remove(j)
    pv[alive[0]] = 1.0
    order[alive[0]] = m
    return pd.DataFrame(dict(model=names, p_mcs=pv, in_mcs=pv >= alpha, elim_order=order)).sort_values(
        "p_mcs", ascending=False
    )


# ---------------- цілеве управління волатильністю
@lru_cache(maxsize=8)
def simple_ret1(a):
    """Проста дохідність від t до t + 1 на рядках вибірки (для останнього рядка — NaN)."""
    from targets import _series

    C = _series(a)[1]
    r1 = np.full(len(C), np.nan)
    r1[:-1] = C[1:] / C[:-1] - 1
    return r1


def sigma_star(a, h, train_rows):
    """σ* — медіана √RV^(h) навчальної частини статичної моделі."""
    rv = T.rv_fwd(a, h)[train_rows]
    return float(np.median(np.sqrt(rv[np.isfinite(rv)])))


def vol_target(a, rows, sig2, s_star, cost_mult=1.0):
    """Денні дохідності стратегії w_t = min(1, σ*/σ̂_t), без кредитного плеча; витрати — COST × |Δw| (вхід у перший день
    теж)."""
    r = simple_ret1(a)[rows]
    ok = np.isfinite(r)
    w = np.minimum(1.0, s_star / np.sqrt(np.asarray(sig2, float)))
    dw = np.abs(np.diff(np.r_[0.0, w]))
    ret = w * r - COST[a] * cost_mult * dw
    return ret[ok], w[ok]


def econ(a, ret, w=None):
    """Економічні метрики стратегії (ana.econ_metrics) і характеристики ваг w: частка w < 1, середнє, оборот."""
    from ana import econ_metrics

    out = econ_metrics(a, ret)
    if w is not None:
        out.update(
            share_w_lt1=float((w < 1).mean()),
            mean_w=float(w.mean()),
            turnover=float(np.abs(np.diff(np.r_[0.0, w])).sum() / len(w) * PER[a]),
        )
    return out


if __name__ == "__main__":
    # самоперевірка на синтетичних даних
    rng = np.random.default_rng(1)
    n = 1500
    s2 = np.exp(rng.normal(-9, 0.7, n))
    rv = s2 * rng.chisquare(6, n) / 6
    F = np.column_stack([s2, s2 * 1.02, s2 * np.exp(rng.normal(0, 0.15, n)), s2 * 1.6, s2 * 0.6])
    Lm = np.column_stack([V.qlike_series(rv, F[:, i]) for i in range(F.shape[1])])
    print(mcs(Lm, ["true", "×1,02", "шум", "×1,6", "×0,6"]).to_string(index=False))
    c = compare(rv, F[:, 0], F[:, 3], 14)
    print("ΔQLIKE true − ×1,6:", {k: round(v, 4) for k, v in c.items()})
    Li = np.column_stack([V.qlike_series(rv, s2 * np.exp(rng.normal(0, 0.05, n))) for _ in range(4)])
    print("однакові моделі — у множині:", int(mcs(Li).in_mcs.sum()), "з 4")
