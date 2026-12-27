"""Бібліотека перевірки індикаторів-передвісників (підрозділ 2.1, формули (2.29)–(2.34); протокол
validation/Протокол_валідації_передвісників.md).

Позначення: τ — точка відліку (індекс рядка: день початку ядра події t0 або спокійний день), H — довжина передкризового
вікна, h = H // 3 — довжина сегментів, W — ширина вікна індикатора, L = W — мінімальний інтервал між головними подіями.
Усі індекси — номери рядків ряду активу (торгові дні для S&P 500 і Brent, календарні для BTC-USD).
Формули П.1–П.7 у описах функцій — нумерація протоколу.
"""

import numpy as np, pandas as pd
from pathlib import Path

R = Path(__file__).resolve().parents[1]
W = {'SPX': 250, 'BTC': 100, 'BRENT': 250}
ASSETS = ['SPX', 'BTC', 'BRENT']
SEED = 20261013
PSEUDO_SPACING = 30  # мінімальна відстань між псевдоподіями плацебо-тесту (H/2)


# ------------------------------------------------------------------ події та спокійні якорі
def load_catalog():
    """Усі кваліфіковані просідання (A) і головні події з походженням і придатністю (M)."""
    A = pd.read_csv(R / 'events' / 'catalog_all.csv', parse_dates=['t0', 't1', 'peak', 'trough'])
    M = pd.read_csv(R / 'events' / 'catalog_main_final.csv', parse_dates=['t0', 't1', 'peak', 'trough'])
    return A, M


def n_rows(asset):
    """Кількість рядків (днів) ряду активу."""
    return len(pd.read_csv(R / 'data' / f'series_{asset}.csv', usecols=[0]))


def calm_mask(asset, H, A, M, n=None, sep=None):
    """Спокійні якорі τ (протокол, розд. 3): (а) τ − t1 ≥ L для кожної попередньої головної події;
    (б) жодне кваліфіковане ядро не починається в [τ; τ + H]; (в) τ не всередині кваліфікованого ядра;
    (г) τ ≥ W + H; (ґ) τ + H ≤ останній рядок."""
    n = n or n_rows(asset)
    w = W[asset]
    sep = sep or w
    ok = np.ones(n, bool)
    ok[: w + H] = False
    ok[n - H :] = False
    for r in A[A.asset == asset].itertuples():
        ok[max(r.i0 - H, 0) : r.i0 + 1] = False
        ok[r.i0 : r.i1 + 1] = False
    for r in M[M.asset == asset].itertuples():
        ok[r.i1 : min(r.i1 + sep, n)] = False
    return ok


# ------------------------------------------------------------------ статистика передвісника
def delta_series(I, H, min_frac=0.8):
    """Δ_H(τ) = Ī[τ−h; τ−1] − Ī[τ−H; τ−H+h−1], h = H // 3 (формула П.1). Повертає масив довжини len(I),
    де елемент τ — значення для якоря τ (NaN, якщо в сегменті менше min_frac непропущених значень)."""
    I = pd.Series(np.asarray(I, float))
    h = H // 3
    m = I.rolling(h, min_periods=int(np.ceil(min_frac * h))).mean().values
    out = np.full(len(I), np.nan)
    tau = np.arange(H, len(I))
    out[tau] = m[tau - 1] - m[tau - H + h - 1]
    return out


def robust_z(x, ref):
    """Стандартизація за спокійними днями: (x − медіана)/(1,4826·MAD) (формула П.2)."""
    ref = ref[~np.isnan(ref)]
    med = np.median(ref)
    mad = 1.4826 * np.median(np.abs(ref - med))
    return (x - med) / mad if mad > 0 else np.full_like(x, np.nan)


# ------------------------------------------------------------------ ROC-AUC
def auc(pos, neg):
    """AUC = P(X_pos > X_neg) + 0,5·P(=) (формула П.3, статистика Манна–Уїтні)."""
    pos = pos[~np.isnan(pos)]
    neg = neg[~np.isnan(neg)]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    s = np.sort(neg)
    lo = np.searchsorted(s, pos, 'left')
    hi = np.searchsorted(s, pos, 'right')
    return float(np.mean((lo + 0.5 * (hi - lo)) / len(s)))


# ------------------------------------------------------------------ плацебо
def pseudo_sets(calm_idx, n_e, R_rep=9999, spacing=PSEUDO_SPACING, seed=SEED):
    """R_rep наборів по n_e псевдоподій із спокійних якорів з мінімальною відстанню spacing (послідовний випадковий
    відбір)."""
    rng = np.random.default_rng(seed)
    calm_idx = np.asarray(calm_idx)
    out = np.empty((R_rep, n_e), dtype=np.int64)
    span = calm_idx.max() + spacing + 1
    for r in range(R_rep):
        blocked = np.zeros(span, bool)
        sel = []
        for c in calm_idx[rng.permutation(len(calm_idx))]:
            if not blocked[c]:
                sel.append(c)
                blocked[max(c - spacing + 1, 0) : c + spacing] = True
                if len(sel) == n_e:
                    break
        if len(sel) < n_e:
            raise RuntimeError('недостатньо спокійних якорів для плацебо')
        out[r] = sel
    return out


def placebo_auc_null(delta, calm_idx, sets):
    """Нульовий розподіл AUC: псевдоподії проти решти спокійних якорів (точний ранговий розрахунок)."""
    d = delta[calm_idx]
    ok = ~np.isnan(d)
    pos_in_calm = -np.ones(delta.shape[0], dtype=np.int64)
    pos_in_calm[calm_idx] = np.arange(len(calm_idx))
    if ok.all():
        rk = pd.Series(d).rank().values  # ранги серед спокійних (середні для зв'язок)
        S = pos_in_calm[sets]
        n_e = sets.shape[1]
        n_c = len(d)
        Rs = rk[S].sum(axis=1)
        return (Rs - n_e * (n_e + 1) / 2) / (n_e * (n_c - n_e))
    res = np.empty(len(sets))
    for k, s in enumerate(sets):
        mask = np.zeros(len(d), bool)
        mask[pos_in_calm[s]] = True
        res[k] = auc(d[mask], d[~mask])
    return res


def two_sided_p(obs, null):
    """Двобічне p-значення тесту циклічного зсуву за відхиленням AUC від 0,5 (формула (2.31))."""
    null = null[~np.isnan(null)]
    return (1 + np.sum(np.abs(null - 0.5) >= abs(obs - 0.5) - 1e-12)) / (len(null) + 1)


# ------------------------------------------------------------------ бутстреп-інтервал AUC
def stationary_bootstrap_idx(n, mean_block, rng):
    """Індекси стаціонарного бутстрепу (Politis, Romano, 1994): блоки з геометричною довжиною, циклічне продовження."""
    new = rng.random(n) < 1.0 / mean_block
    new[0] = True
    starts = rng.integers(n, size=n)
    blk = np.cumsum(new) - 1  # номер блоку для кожної позиції
    first = np.flatnonzero(new)  # позиція початку кожного блоку
    offset = np.arange(n) - first[blk]
    return (starts[first][blk] + offset) % n


def auc_ci(pos, neg_ordered, B=2000, mean_block=60, seed=SEED, level=0.95):
    """95 % ДІ: події — бутстреп з поверненням; спокійні якорі (у часовому порядку) — стаціонарний бутстреп."""
    rng = np.random.default_rng(seed)
    pos = pos[~np.isnan(pos)]
    neg = neg_ordered[~np.isnan(neg_ordered)]
    vals = np.empty(B)
    for b in range(B):
        pb = pos[rng.integers(len(pos), size=len(pos))]
        nb = neg[stationary_bootstrap_idx(len(neg), mean_block, rng)]
        vals[b] = auc(pb, nb)
    a = (1 - level) / 2
    return float(np.quantile(vals, a)), float(np.quantile(vals, 1 - a))


# ------------------------------------------------------------------ множинність
def bh(p):
    """Поправка Бенджаміні–Хохберга (формула (2.32)); пропуски лишаються пропусками."""
    p = np.asarray(p, float)
    out = np.full(len(p), np.nan)
    ok = ~np.isnan(p)
    q = p[ok]
    m = len(q)
    if m == 0:
        return out
    o = np.argsort(q)
    adj = q[o] * m / np.arange(1, m + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    res = np.empty(m)
    res[o] = np.minimum(adj, 1)
    out[ok] = res
    return out


def holm(p):
    """Поправка Холма (формула (2.32)); пропуски лишаються пропусками."""
    p = np.asarray(p, float)
    out = np.full(len(p), np.nan)
    ok = ~np.isnan(p)
    q = p[ok]
    m = len(q)
    if m == 0:
        return out
    o = np.argsort(q)
    adj = q[o] * (m - np.arange(m))
    adj = np.maximum.accumulate(adj)
    res = np.empty(m)
    res[o] = np.minimum(adj, 1)
    out[ok] = res
    return out


# ------------------------------------------------------------------ час випередження
THETAS = [0.5, 1.0, 1.5, 2.0, 2.5]
PERSIST = 3


def alarms(zs, s, theta, persist=PERSIST):
    """Сигнал у день t: s·Δ̃ ≥ θ протягом persist днів поспіль, що закінчуються днем t (формула П.6)."""
    a = (s * zs >= theta).astype(float)
    a[np.isnan(zs)] = 0
    run = pd.Series(a).rolling(persist, min_periods=persist).sum().values
    return run >= persist


def first_alarm_lead(al, tau, H):
    """Час випередження ℓ = τ − t_a, t_a — перший сигнальний день у [τ − H; τ − 1] (формула П.7); NaN — пропуск."""
    seg = al[tau - H : tau]
    if not seg.any():
        return np.nan
    return float(H - np.argmax(seg))


def window_has_alarm(al, taus, H):
    """Чи є сигнал у вікні [τ − H; τ − 1] для кожної точки відліку τ."""
    c = np.concatenate([[0], np.cumsum(al.astype(int))])
    taus = np.asarray(taus)
    return (c[taus] - c[taus - H]) > 0


def lead_time_eval(zs_series, ev_taus, calm_taus, split_tau, H, auc_sign):
    """θ і напрям — на навчальних подіях (τ ≤ split_tau) за індексом Юдена; оцінка — на тестових."""
    s = 1.0 if auc_sign >= 0 else -1.0
    ev_taus = np.asarray(ev_taus)
    calm_taus = np.asarray(calm_taus)
    tr_e, te_e = ev_taus[ev_taus <= split_tau], ev_taus[ev_taus > split_tau]
    tr_c, te_c = calm_taus[calm_taus <= split_tau], calm_taus[calm_taus > split_tau]
    best = None
    for th in THETAS:
        al = alarms(zs_series, s, th)
        hr = window_has_alarm(al, tr_e, H).mean()
        far = window_has_alarm(al, tr_c, H).mean()
        J = hr - far
        if best is None or J > best[0] + 1e-12 or (abs(J - best[0]) <= 1e-12 and th > best[1]):
            best = (J, th, hr, far)
    J, th, hr_tr, far_tr = best
    res = dict(sign=s, theta=th, J_train=J, HR_train=hr_tr, FAR_train=far_tr)
    if J <= 0:
        res.update(
            HR_test=np.nan,
            FAR_test=np.nan,
            NSR_test=np.nan,
            lead_median=np.nan,
            lead_q1=np.nan,
            lead_q3=np.nan,
            n_test=len(te_e),
        )
        return res
    al = alarms(zs_series, s, th)
    hr = window_has_alarm(al, te_e, H).mean() if len(te_e) else np.nan
    far = window_has_alarm(al, te_c, H).mean() if len(te_c) else np.nan
    leads = np.array([first_alarm_lead(al, t, H) for t in te_e])
    leads = leads[~np.isnan(leads)]
    res.update(
        HR_test=hr,
        FAR_test=far,
        NSR_test=(far / hr) if hr and hr > 0 else np.nan,
        lead_median=np.median(leads) if len(leads) else np.nan,
        lead_q1=np.quantile(leads, 0.25) if len(leads) else np.nan,
        lead_q3=np.quantile(leads, 0.75) if len(leads) else np.nan,
        n_test=len(te_e),
    )
    return res


# ------------------------------------------------------------------ плацебо циклічного зсуву (основний тест)
def shift_offsets(n, R_rep=9999, min_shift=None, seed=SEED):
    """R_rep різних зсувів δ ∈ [min_shift; n − min_shift] без повторень."""
    rng = np.random.default_rng(seed)
    cand = np.arange(min_shift, n - min_shift + 1)
    return rng.choice(cand, size=min(R_rep, len(cand)), replace=False)


def shift_null(delta, groups, calm_idx, offsets):
    """Нульові розподіли AUC за циклічного зсуву ряду Δ відносно календаря подій (формула П.4).
    groups: dict назва → масив індексів подій. Повертає dict назва → масив AUC (len(offsets))."""
    out = {g: np.empty(len(offsets)) for g in groups}
    n = len(delta)
    calm_idx = np.asarray(calm_idx)
    for k, s in enumerate(offsets):
        # еквівалентно np.roll(delta, −s)[i] = delta[(i + s) mod n]; збираються лише потрібні елементи (швидше)
        c = delta[(calm_idx + s) % n]
        c = np.sort(c[~np.isnan(c)])
        for g, ev in groups.items():
            p = delta[(np.asarray(ev) + s) % n]
            p = p[~np.isnan(p)]
            if len(p) == 0 or len(c) == 0:
                out[g][k] = np.nan
                continue
            lo = np.searchsorted(c, p, 'left')
            hi = np.searchsorted(c, p, 'right')
            out[g][k] = np.mean((lo + 0.5 * (hi - lo)) / len(c))
    return out


# ------------------------------------------------------------------ приріст понад контрольні ряди (волатильність, Δα)
def residualize(delta, controls, calm_idx):
    """Залишок Δ_I після лінійної регресії на Δ контрольних рядів; коефіцієнти — МНК на спокійних якорях (формула П.5)."""
    X = np.column_stack([np.ones(len(delta))] + [np.asarray(c, float) for c in controls])
    ok = np.zeros(len(delta), bool)
    ok[calm_idx] = True
    ok &= ~np.isnan(delta) & ~np.isnan(X).any(axis=1)
    beta, *_ = np.linalg.lstsq(X[ok], delta[ok], rcond=None)
    return delta - X @ beta


# ------------------------------------------------------------------ об'єднана вибірка трьох ринків


def origin_diff_perm(d_endo, d_exo, d_calm, R_rep=9999, seed=SEED):
    """Різниця AUC_енд − AUC_екз (кожна проти спокійних якорів); нуль — перестановка міток походження."""
    rng = np.random.default_rng(seed)
    allv = np.concatenate([d_endo, d_exo])
    n1 = len(d_endo)
    obs = auc(d_endo, d_calm) - auc(d_exo, d_calm)
    s = np.sort(d_calm[~np.isnan(d_calm)])
    F = lambda v: (
        np.searchsorted(s, v, 'left') + 0.5 * (np.searchsorted(s, v, 'right') - np.searchsorted(s, v, 'left'))
    ) / len(s)
    u = F(allv)
    null = np.empty(R_rep)
    for r in range(R_rep):
        p = rng.permutation(len(allv))
        null[r] = np.nanmean(u[p[:n1]]) - np.nanmean(u[p[n1:]])
    return obs, (1 + np.sum(np.abs(null) >= abs(obs) - 1e-12)) / (R_rep + 1)
