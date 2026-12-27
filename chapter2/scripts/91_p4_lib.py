"""Бібліотека перевірки в межах режиму вибухового зростання (підрозділ 2.3; протокол
validation/Протокол_П4_сигнал_бульбашки.md).

Позначення: F(t) — щоденна причинна ознака режиму (90_p4_regime.py); точка відліку τ належить до режиму, якщо
F(τ − 1) = 1; Δ_H(τ) — зміна індикатора за вікно [τ − H; τ − 1] (20_validation_lib.delta_series); h_f — горизонт до
початку ядра події. Усі індекси — номери рядків ряду активу.
"""

import importlib.util, numpy as np, pandas as pd
from pathlib import Path

R = Path(__file__).resolve().parents[1]
_s = importlib.util.spec_from_file_location('vl', R / 'scripts' / '20_validation_lib.py')
vl = importlib.util.module_from_spec(_s)
_s.loader.exec_module(vl)
W = vl.W
ASSETS = vl.ASSETS
SEED = 20261113
H_MAIN = 60

# ------------------------------------------------------------------ індикатори (порядок і назви — як у
# 30_indicators.py)
ENT = [
    'ApEn',
    'SampEn',
    'FuzzEn',
    'K2En',
    'CondEn',
    'PermEn',
    'DispEn',
    'SyDyEn',
    'BubbEn',
    'SlopEn',
    'IncrEn',
    'DistEn',
    'GridEn',
    'RangEn',
    'DivEn',
    'CoSiEn',
    'PhasEn',
    'AttnEn',
    'EnofEn',
    'SpecEn',
]
MF = [
    'dAlpha',
    'dF',
    'AlphaMax',
    'AlphaMin',
    'AlphaMean',
    'Alpha0',
    'dAlphaR',
    'dAlphaL',
    'Asym',
    'dS',
    'D1',
    'D2',
    'hFI',
    'AlphaCF',
    'Carea',
    'dDL',
    'dDR',
]
RQA = ['RR', 'DET', 'DIV', 'L', 'LEn', 'LAM', 'TT', 'VEn', 'WEn', 'Wavg', 'VDiv', 'WVDiv', 'DETRR', 'LAMDET', 'DiagRR']
NVG = [
    'AlgConn',
    'Energy',
    'SpecRad',
    'SpecGap',
    'SpecMom3',
    'NatConn',
    'GIC',
    'DegMax',
    'EigC',
    'CloseC',
    'InfoC',
    'BetwMax',
    'HarmC',
    'Assort',
    'AvgDegConn',
    'AvgClust',
    'Transit',
    'SqClust',
    'Density',
    'Diameter',
    'Radius',
    'LocEff',
    'GlobEff',
    'ApLen',
    'SmallW',
    'TSP',
]
NAMES = ENT + MF + RQA + NVG
CTRL = ['SigmaW', 'KurtW', 'RetW']
PARADIGM = {
    **{n: 'ентропії' for n in ENT},
    **{n: 'MF-DFA' for n in MF},
    **{n: 'RQA' for n in RQA},
    **{n: 'граф видимості' for n in NVG},
}
assert len(NAMES) == 78

# Підтверджувальна сім'я: 20 показників, значущих у всіх трьох варіантах розвідувального аналізу (П1), з напрямом
# (+1 — зростання перед подією, AUC > 0,5; −1 — зниження, AUC < 0,5), узятим зі знака розвідувального AUC − 0,5.
CONF = {
    'ApEn': -1,
    'EnofEn': -1,
    'IncrEn': -1,
    'SlopEn': -1,
    'SyDyEn': -1,
    'AlphaCF': 1,
    'AlphaMax': 1,
    'dDL': 1,
    'hFI': 1,
    'L': 1,
    'LEn': 1,
    'TT': 1,
    'VEn': 1,
    'Wavg': 1,
    'Density': 1,
    'Energy': 1,
    'SpecMom3': 1,
    'GlobEff': 1,
    'HarmC': 1,
    'SmallW': -1,
}
assert len(CONF) == 20 and all(k in NAMES for k in CONF)


# ------------------------------------------------------------------ дані
def n_rows(a):
    """Кількість рядків (днів) ряду активу."""
    return len(pd.read_csv(R / 'data' / f'series_{a}.csv', usecols=[0]))


def load_indicators(a, cols=None):
    """dict назва → масив довжини n (NaN, де індикатора немає)."""
    cols = cols or (NAMES + CTRL)
    df = pd.read_parquet(R / 'indicators' / f'{a}_indicators.parquet', columns=['t'] + cols)
    n = n_rows(a)
    out = {}
    for c in cols:
        x = np.full(n, np.nan)
        x[df.t.values] = df[c].values.astype(float)
        x[~np.isfinite(x)] = np.nan
        out[c] = x
    return out, n


def load_regime(a):
    """F(t) ∈ {0, 1} довжини n; до t = 2W − 1 ознаки немає (0)."""
    r = pd.read_csv(R / 'validation' / 'p4' / f'regime_{a}.csv')
    n = n_rows(a)
    F = np.zeros(n, np.int8)
    F[r.t.values] = r.regime.values
    assert r.t.min() == 2 * W[a] - 1 and r.t.max() == n - 1 and len(r) == n - 2 * W[a] + 1
    return F


def load_catalog():
    """Усі кваліфіковані просідання і головні події (20_validation_lib.load_catalog)."""
    return vl.load_catalog()


# ------------------------------------------------------------------ класи якорів
def classes(a, F, A_, M_, hf, H=H_MAIN, only_B=False):
    """Позитивні й негативні якорі режиму ринку a.
    Якір τ у режимі: F(τ − 1) = 1. Придатний: W + H ≤ τ ≤ n − hf.
    Позитивний: якір режиму, для якого ядро придатної головної події починається в [τ; τ + hf − 1] (τ ∈ [i0 − hf + 1;
    i0]). Вилучені (ні позитивні, ні негативні): (а) hf якорів перед початком будь-якого іншого кваліфікованого ядра;
    (б) якорі всередині кваліфікованого ядра; (в) W якорів після кінця ядра головної події.
    Негативні: решта якорів режиму. Повертає P, N (індекси), ev (номер події каталогу для кожного позитивного якоря)."""
    n = len(F)
    w = W[a]
    reg = np.zeros(n, bool)
    reg[1:] = F[:-1] == 1
    valid = np.zeros(n, bool)
    valid[w + H : n - hf + 1] = True
    E = M_[(M_.asset == a) & M_.eligible]
    if only_B:
        E = E[E.B.astype(bool)]
    pos = np.zeros(n, bool)
    ev_of = np.full(n, -1)
    for k, r in zip(E.index, E.itertuples()):
        lo = max(int(r.i0) - hf + 1, 0)
        pos[lo : int(r.i0) + 1] = True
        ev_of[lo : int(r.i0) + 1] = k
    excl = np.zeros(n, bool)
    for r in A_[A_.asset == a].itertuples():
        excl[max(int(r.i0) - hf + 1, 0) : int(r.i0) + 1] = True
        excl[int(r.i0) : int(r.i1) + 1] = True
    for r in M_[M_.asset == a].itertuples():
        excl[int(r.i1) : min(int(r.i1) + w, n)] = True
    P = np.flatnonzero(reg & valid & pos)
    N = np.flatnonzero(reg & valid & ~pos & ~excl)
    return P, N, ev_of[P]


def episodes(idx):
    """Кількість відрізків послідовних індексів."""
    idx = np.asarray(idx)
    return 0 if len(idx) == 0 else int(1 + np.sum(np.diff(idx) > 1))


# ------------------------------------------------------------------ статистика і тест
def _auc(pos, neg):
    """AUC = P(X_pos > X_neg) + 0,5·P(=) без пропусків."""
    pos = pos[~np.isnan(pos)]
    neg = neg[~np.isnan(neg)]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    s = np.sort(neg)
    lo = np.searchsorted(s, pos, 'left')
    hi = np.searchsorted(s, pos, 'right')
    return float(np.mean((lo + 0.5 * (hi - lo)) / len(s)))


def _std_market(vp, vn, Xp=None, Xn=None, min_neg=30):
    """Значення ринку на (зсунутих) якорях → залишок після МНК-регресії на контрольні величини (коефіцієнти — на
    негативних якорях) → стандартизація за медіаною і MAD негативних якорів. Повертає (z_pos, z_neg) або None."""
    if Xn is not None:
        okn = ~np.isnan(vn) & ~np.isnan(Xn).any(axis=1)
        if okn.sum() < min_neg:
            return None
        A = np.column_stack([np.ones(okn.sum()), Xn[okn]])
        beta, *_ = np.linalg.lstsq(A, vn[okn], rcond=None)
        vn = vn - beta[0] - Xn @ beta[1:]
        vp = vp - beta[0] - Xp @ beta[1:]
    ref = vn[~np.isnan(vn)]
    if len(ref) < min_neg:
        return None
    med = np.median(ref)
    mad = 1.4826 * np.median(np.abs(ref - med))
    if not mad > 0:
        return None
    return (vp - med) / mad, (vn - med) / mad


def pooled_stat(D, P, N, shift, C=None):
    """AUC об'єднаної вибірки: D — dict ринок → ряд Δ; P, N — dict ринок → якорі; shift — dict ринок → зсув;
    C — dict ринок → матриця (n × k) Δ контрольних величин або None. Стандартизація і регресія — для кожного зсуву
        заново.
    """
    pos, neg = [], []
    for a in D:
        n = len(D[a])
        ip = (P[a] + shift[a]) % n
        im = (N[a] + shift[a]) % n
        r = _std_market(D[a][ip], D[a][im], None if C is None else C[a][ip], None if C is None else C[a][im])
        if r is None:
            continue
        pos.append(r[0])
        neg.append(r[1])
    if not pos:
        return np.nan
    return _auc(np.concatenate(pos), np.concatenate(neg))


def offsets(markets, R_rep, seed):
    """Зсуви δ ∈ [W + H; n − W − H] для кожного ринку: без повторень, а якщо різних зсувів менше за R_rep — з
    доповненням повторним вибором (як для BTC-USD в основному протоколі)."""
    out = {}
    for j, a in enumerate(markets):
        n = n_rows(a)
        o = vl.shift_offsets(n, R_rep, min_shift=W[a] + H_MAIN, seed=seed + j)
        if len(o) < R_rep:
            o = np.concatenate([o, np.random.default_rng(seed + 100 + j).choice(o, R_rep - len(o))])
        out[a] = o.astype(np.int64)
    return out


def shift_test(D, P, N, offs, C=None):
    """Спостережений AUC і нульовий розподіл за циклічного зсуву рядів Δ (і контрольних величин) відносно календаря."""
    zero = {a: 0 for a in D}
    obs = pooled_stat(D, P, N, zero, C)
    Rr = len(next(iter(offs.values())))
    null = np.empty(Rr)
    for k in range(Rr):
        null[k] = pooled_stat(D, P, N, {a: int(offs[a][k]) for a in D}, C)
    return obs, null


def p_one_sided(obs, null, sign):
    """Однобічне p у заявленому напрямі: sign = +1 — AUC > 0,5; −1 — AUC < 0,5."""
    null = null[~np.isnan(null)]
    if np.isnan(obs) or len(null) == 0:
        return np.nan
    k = np.sum(null >= obs - 1e-12) if sign > 0 else np.sum(null <= obs + 1e-12)
    return (1 + k) / (len(null) + 1)


def p_two_sided(obs, null):
    """Двобічне p-значення тесту циклічного зсуву за відхиленням AUC від 0,5."""
    null = null[~np.isnan(null)]
    if np.isnan(obs) or len(null) == 0:
        return np.nan
    return (1 + np.sum(np.abs(null - 0.5) >= abs(obs - 0.5) - 1e-12)) / (len(null) + 1)


def composite(Ds, signs):
    """Зведений ряд: середнє s_i·Δ_i/σ_i за показниками, σ_i — 1,4826·MAD ряду Δ_i за всім рядом ринку (не залежить від
    календаря, тому не змінюється за зсуву); значення є, якщо наявні щонайменше 80 % показників."""
    Z = []
    for d, s in zip(Ds, signs):
        v = d[~np.isnan(d)]
        med = np.median(v)
        mad = 1.4826 * np.median(np.abs(v - med))
        Z.append(s * (d - med) / mad)
    Z = np.vstack(Z)
    ok = np.mean(~np.isnan(Z), axis=0) >= 0.8
    out = np.full(Z.shape[1], np.nan)
    out[ok] = np.nanmean(Z[:, ok], axis=0)
    return out


bh = vl.bh
holm = vl.holm
delta_series = vl.delta_series
