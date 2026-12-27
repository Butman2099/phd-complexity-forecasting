"""78 індикаторів складності і 4 контрольні величини для одного вікна цін (підрозділ 2.1, формули (2.6)–(2.28),
табл. 2.3–2.6; відповідність позначень функціям — табл. В.2 додатка В).

Вікно — W цін закриття [t − W + 1; t] (лише минулі дані). Перетворення ряду за парадигмами (формула (2.28), рис. 2.4):
  ентропії (20) і RQA (15) — ціни, стандартизовані у вікні: (P − mean)/sd (ddof = 1);
  MF-DFA (17) і контрольні величини — лог-доходності вікна (W − 1 значень), для MF-DFA стандартизовані;
  граф видимості (26) — вихідні ціни.
Контрольні величини (σ_W, K_W, AC1, R_W) використовує перевірка в межах режиму вибухового зростання (90–95).
«Лаб. 3, 7, 14» у коментарях — лабораторні роботи навчального посібника, з кодом яких звірено реалізації
(31_check_labs.py).
"""

import math, warnings
import numpy as np

np.NaN = np.nan
np.Inf = np.inf
np.NAN = np.nan
np.infty = np.inf
np.math = math  # EntropyHub 2.0 + NumPy 2
warnings.filterwarnings('ignore')
import EntropyHub as EH
import neurokit2 as nk
import igraph as ig
import networkx as nx
from ts2vg import NaturalVG
from numba import njit

# ------------------------------------------------------------------ назви
ENT_NAMES = [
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
MF_NAMES = [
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
RQA_NAMES = [
    'RR',
    'DET',
    'DIV',
    'L',
    'LEn',
    'LAM',
    'TT',
    'VEn',
    'WEn',
    'Wavg',
    'VDiv',
    'WVDiv',
    'DETRR',
    'LAMDET',
    'DiagRR',
]
NVG_NAMES = [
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
CTRL_NAMES = ['SigmaW', 'KurtW', 'AC1', 'RetW']
ALL_NAMES = ENT_NAMES + MF_NAMES + RQA_NAMES + NVG_NAMES
assert (len(ENT_NAMES), len(MF_NAMES), len(RQA_NAMES), len(NVG_NAMES)) == (20, 17, 15, 26)


def zs(x):
    """Стандартизація у вікні: (x − середнє)/sd, ddof = 1; NaN, якщо ряд сталий."""
    x = np.asarray(x, float)
    s = x.std(ddof=1)
    return (x - x.mean()) / s if s > 0 else np.full_like(x, np.nan)


def _last(x):
    """Останнє значення результату бібліотечної функції як float (NaN, якщо нескінченне)."""
    v = float(np.atleast_1d(np.asarray(x, dtype=float)).ravel()[-1])
    return v if np.isfinite(v) else np.nan


# ------------------------------------------------------------------ ентропії (20)
def spec_en(s):
    """Спектральна ентропія за формулою EntropyHub.SpecEn (N = 2n + 1, діапазон частот [0; 1], нормування на ln F_x),
    але з умовою 0·ln 0 = 0: у EntropyHub 2.0 нульові значення Pxx дають NaN (≈ 3,7 % вікон BTC)."""
    s = np.squeeze(s)
    N = 2 * len(s) + 1
    Fx = int(np.ceil(N / 2))
    Pt = np.abs(np.fft.fft(np.convolve(s, s), N))
    Pxx = Pt[:Fx] / Pt[:Fx].sum()
    nz = Pxx > 0
    return float(-np.sum(Pxx[nz] * np.log(Pxx[nz])) / np.log(Fx))


def entropies(p):
    """20 ентропійних мір (табл. 2.3, формули (2.6)–(2.10)) для стандартизованих цін вікна."""
    s = zs(p)
    if np.isnan(s).any():
        return np.full(20, np.nan)
    f = [
        lambda: EH.ApEn(s, m=2, tau=1, r=0.2)[0],
        lambda: EH.SampEn(s, m=2, tau=1, r=0.2)[0],
        lambda: EH.FuzzEn(s, m=2, tau=1, r=(0.2, 2.0))[0],
        lambda: EH.K2En(s, m=2, tau=1, r=0.2)[0],
        lambda: EH.CondEn(s, m=2, tau=1, c=6)[0],
        lambda: EH.PermEn(s, m=3, tau=1, Norm=True)[1],
        lambda: EH.DispEn(s, m=2, tau=1, c=3, Norm=True)[0],
        lambda: EH.SyDyEn(s, m=2, tau=1, c=3, Norm=True)[0],
        lambda: EH.BubbEn(s, m=2, tau=1)[0],
        lambda: EH.SlopEn(s, m=2, tau=1, Lvls=(5, 45))[0],
        lambda: EH.IncrEn(s, m=2, tau=1, R=4),
        lambda: EH.DistEn(s, m=2, tau=1, Bins='Sturges', Norm=True)[0],
        lambda: EH.GridEn(s, m=3, tau=1)[0],
        lambda: EH.RangEn(s, m=2, tau=1, r=0.2)[0],
        lambda: EH.DivEn(s, m=2, tau=1, r=5)[0],
        lambda: EH.CoSiEn(s, m=2, tau=1, r=0.1)[0],
        lambda: EH.PhasEn(s, K=4, tau=1),
        lambda: EH.AttnEn(s)[0],
        lambda: EH.EnofEn(s, tau=10, S=10)[0],
        lambda: spec_en(s),
    ]
    out = np.empty(20)
    for i, g in enumerate(f):
        try:
            out[i] = _last(g())
        except Exception:
            out[i] = np.nan
    return out


# ------------------------------------------------------------------ MF-DFA (17), власна реалізація за лаб. 7
Q = np.arange(-5, 6, dtype=float)


def mf_scales(N, kind='log'):
    """Масштаби MF-DFA: kind = "log" — 20 лог-рівномірних 10…N/2 (основний варіант); інакше — лінійні 10…N (S7)."""
    if kind == 'log':  # основний варіант: 20 лог-рівномірних масштабів 10…N/2
        return np.unique(np.round(np.logspace(np.log10(10), np.log10(N // 2), 20)).astype(int))
    return np.arange(10, N + 1)  # лаб. 7: лінійні 10…W − 1 (вікно W цін дає N = W − 1 доходностей)


def fluct(x, scales, order=1):
    """F_q(s) з сегментацією з обох кінців (2N_s сегментів), детрендування поліномом порядку order;
    q = 0 — логарифмічне усереднення. x — ряд (стандартизовані доходності), профіль Y = cumsum(x − mean)."""
    Y = np.cumsum(x - x.mean())
    N = len(Y)
    F = np.empty((len(Q), len(scales)))
    for j, s in enumerate(scales):
        ns = N // s
        segs = np.concatenate([Y[: ns * s].reshape(ns, s), Y[N - ns * s :].reshape(ns, s)])
        t = np.arange(s, dtype=float)
        V = np.vander(t, order + 1)
        coef, *_ = np.linalg.lstsq(V, segs.T, rcond=None)
        res = segs.T - V @ coef
        F2 = np.mean(res**2, axis=0)
        for i, q in enumerate(Q):
            F[i, j] = np.exp(0.5 * np.mean(np.log(F2))) if q == 0 else np.mean(F2 ** (q / 2)) ** (1 / q)
    return F


def mfdfa_from_h(h):
    """17 показників за визначеннями лаб. 7 (D0 ≡ 1 вилучено; D2 = τ(2), у коді лаб. 7 індекс помилковий)."""
    tau = Q * h - 1
    alpha = np.gradient(tau, Q, edge_order=2)
    f = Q * alpha - tau
    Cq = -np.gradient(alpha, Q, edge_order=2)
    Carea = np.trapezoid(np.abs(Cq), Q)
    amax, amin = alpha.max(), alpha.min()
    a0 = alpha[np.nanargmax(f)]
    dR, dL = amax - a0, a0 - amin
    iq = lambda q: int(np.argmin(np.abs(Q - q)))
    Dq = np.where(Q != 1, tau / np.where(Q != 1, Q - 1, 1), -tau)
    hFI = np.sum(np.gradient(np.gradient(h, Q, edge_order=2), Q, edge_order=2) ** 2) / (2 * np.max(np.abs(Q)) + 2)
    aCF = np.sum(np.gradient(h, edge_order=2) ** 2 / np.gradient(Q, edge_order=2))
    return np.array(
        [
            amax - amin,
            f[-1] - f[0],
            amax,
            amin,
            alpha.mean(),
            a0,
            dR,
            dL,
            (dL - dR) / (dL + dR) if (dL + dR) > 0 else np.nan,
            dR - dL,
            f[iq(1)],
            tau[iq(2)],
            hFI,
            aCF,
            Carea,
            Dq[0] - Dq[iq(0)],
            Dq[iq(0)] - Dq[-1],
        ]
    )


def mfdfa(p, kind='log', returns='log'):
    """17 мультифрактальних показників (табл. 2.4, формули (2.11)–(2.18)) і h(q) для доходностей вікна."""
    p = np.asarray(p, float)
    r = np.diff(np.log(p)) if returns == 'log' else np.diff(p) / p[:-1]
    x = zs(r)
    if np.isnan(x).any():
        return np.full(17, np.nan), np.full(len(Q), np.nan)
    sc = mf_scales(len(x), kind)
    F = fluct(x, sc)
    ls = np.log(sc)
    h = np.array([np.polyfit(ls, np.log(F[i]), 1)[0] for i in range(len(Q))])
    return mfdfa_from_h(h), h


# ------------------------------------------------------------------ RQA (15), NeuroKit2 як у лаб. 3
def rqa(p):
    """15 мір кількісного рекурентного аналізу (табл. 2.5, формули (2.19)–(2.22)), m = 1, τ = 1, ε = 0,3."""
    s = zs(p)
    if np.isnan(s).any():
        return np.full(15, np.nan)
    try:
        r, _ = nk.complexity_rqa(s, delay=1, dimension=1, tolerance=0.3)
    except Exception:
        return np.full(15, np.nan)
    g = lambda k: float(r[k].iloc[0]) if hasattr(r[k], 'iloc') else float(r[k])
    lam, det = g('Laminarity'), g('Determinism')
    vmax, wmax = g('VMax'), g('WMax')
    vals = [
        g('RecurrenceRate'),
        det,
        g('Divergence'),
        g('L'),
        g('LEn'),
        lam,
        g('TrappingTime'),
        g('VEn'),
        g('WEn'),
        g('W'),
        1.0 / vmax if vmax else np.nan,
        1.0 / wmax if wmax else np.nan,
        g('DeteRec'),
        lam / det if det else np.nan,
        g('DiagRec'),
    ]
    return np.array([v if np.isfinite(v) else np.nan for v in vals])


# ------------------------------------------------------------------ природний граф видимості (26)
@njit(cache=False)
def _local_eff(indptr, indices, n):
    """Середня локальна ефективність (як networkx.local_efficiency): для кожної вершини — глобальна ефективність
    підграфа, індукованого її сусідами (BFS усередині підграфа)."""
    mark = np.full(n, -1, np.int64)
    pos = np.full(n, -1, np.int64)
    total = 0.0
    dist = np.empty(n, np.int64)
    queue = np.empty(n, np.int64)
    for v in range(n):
        nb = indices[indptr[v] : indptr[v + 1]]
        k = nb.shape[0]
        if k < 2:
            continue
        for a in range(k):
            mark[nb[a]] = v
            pos[nb[a]] = a
        s = 0.0
        for a in range(k):
            for b in range(k):
                dist[b] = -1
            src = nb[a]
            dist[a] = 0
            head = 0
            tail = 0
            queue[tail] = src
            tail += 1
            while head < tail:
                u = queue[head]
                head += 1
                du = dist[pos[u]]
                for e in range(indptr[u], indptr[u + 1]):
                    w = indices[e]
                    if mark[w] == v and dist[pos[w]] < 0:
                        dist[pos[w]] = du + 1
                        queue[tail] = w
                        tail += 1
            for b in range(k):
                if b != a and dist[b] > 0:
                    s += 1.0 / dist[b]
        total += s / (k * (k - 1))
    return total / n


def _tsp(Gnx, D):
    """Вартість задачі комівояжера за лаб. 14: обхід мінімального кістякового дерева в глибину від вершини 0,
    сусідні вершини обходу з'єднуються найкоротшими шляхами; вартість = кількість вершин маршруту = 1 + Σ d."""
    T = nx.minimum_spanning_tree(Gnx)
    order = list(nx.dfs_preorder_nodes(T, 0)) + [0]
    return 1 + int(sum(D[order[i], order[i + 1]] for i in range(len(order) - 1)))


def nvg(p):
    """26 мір природного графа видимості (табл. 2.6, формули (2.23)–(2.27)) для цін вікна."""
    p = np.asarray(p, float)
    n = len(p)
    out = np.full(26, np.nan)
    try:
        gts = NaturalVG(directed=None).build(p)
        edges = gts.edges
    except Exception:
        return out
    E = np.array([(min(a, b), max(a, b)) for a, b, *rest in edges], dtype=np.int64)
    E = np.unique(E, axis=0)
    A = np.zeros((n, n))
    A[E[:, 0], E[:, 1]] = 1
    A[E[:, 1], E[:, 0]] = 1
    deg = A.sum(1)
    m = len(E)
    g = ig.Graph(n=n, edges=E.tolist())
    # спектральні
    lam = np.linalg.eigvalsh(A)
    lmax = lam[-1]
    with np.errstate(divide='ignore'):
        dinv = np.where(deg > 0, 1 / np.sqrt(deg), 0)
    Ln = np.eye(n) - dinv[:, None] * A * dinv[None, :]
    alg = np.linalg.eigvalsh(Ln)[1]
    c = (lmax - 2 * np.cos(np.pi / (n + 1))) / (n - 1 - 2 * np.cos(np.pi / (n + 1)))
    out[0:7] = [
        alg,
        np.abs(lam).sum(),
        np.abs(lam).max(),
        lam[-1] - lam[-2],
        np.mean(lam**3),
        np.log(np.mean(np.exp(lam - lmax))) + lmax,
        4 * c * (1 - c),
    ]
    # відстані (одна матриця найкоротших шляхів)
    D = np.array(g.distances(), dtype=float)
    off = ~np.eye(n, dtype=bool)
    ecc = D.max(1)
    # центральності
    w, V = np.linalg.eigh(A)
    v1 = V[:, -1]
    v1 = v1 * np.sign(v1.sum())
    v1 = v1 / np.linalg.norm(v1)
    close = (n - 1) / D.sum(1)
    Lap = np.diag(deg) - A
    C = np.linalg.inv(Lap + np.ones((n, n)) / n)  # для зв'язного графа: L⁺ + J/n
    dC = np.diag(C)
    Reff = dC[:, None] + dC[None, :] - 2 * C
    info = 1.0 / Reff.sum(1)  # current-flow closeness (networkx.information_centrality)
    betw = np.array(g.betweenness(directed=False)) * 2 / ((n - 1) * (n - 2))
    harm = (1.0 / D[off].reshape(n, n - 1)).sum(1)
    out[7:13] = [deg.max(), v1.mean(), close.mean(), info.mean(), betw.max(), harm.mean()]
    # асортативність і середня степенева зв'язність — орієнтований граф «зліва направо» (як у лаб. 14)
    Gd = nx.DiGraph()
    Gd.add_nodes_from(range(n))
    Gd.add_edges_from(E.tolist())
    try:
        out[13] = nx.degree_pearson_correlation_coefficient(Gd)
    except Exception:
        out[13] = np.nan
    out[14] = np.mean(list(nx.average_degree_connectivity(Gd, source='in', target='in').values()))
    # кластеризація
    out[15] = g.transitivity_avglocal_undirected(mode='zero')
    out[16] = g.transitivity_undirected()
    Gnx = gts.as_networkx()  # той самий граф NetworkX, що й у лаб. 14 (порядок ребер — для TSP)
    out[17] = np.mean(list(nx.square_clustering(Gnx).values()))
    # щільність, діаметр, радіус, ефективності, середній шлях
    out[18] = 2 * m / (n * (n - 1))
    out[19] = ecc.max()
    out[20] = ecc.min()
    indptr = np.concatenate([[0], np.cumsum(deg.astype(np.int64))])
    nbrs = np.array([j for i in range(n) for j in np.flatnonzero(A[i])], dtype=np.int64)
    out[21] = _local_eff(indptr, nbrs, n)
    out[22] = (1.0 / D[off]).mean()
    aspl = D[off].mean()
    out[23] = aspl
    # малосвітовість: аналітичні еталони випадкового графа (C_rand = <k>/(n−1); L_rand — Fronczak et al., 2004)
    k = 2 * m / n
    C_rand = k / (n - 1)
    L_rand = (np.log(n) - 0.5772156649) / np.log(k) + 0.5
    out[24] = (out[15] / C_rand) / (aspl / L_rand)
    out[25] = _tsp(Gnx, D)
    return out


# ------------------------------------------------------------------ контрольні ряди (4)
def controls(p):
    """Контрольні величини вікна: σ_W, ексцес K_W, автокореляція AC1 і сумарна доходність R_W."""
    r = np.diff(np.log(np.asarray(p, float)))
    sd = r.std(ddof=1)
    k = np.mean((r - r.mean()) ** 4) / np.mean((r - r.mean()) ** 2) ** 2 - 3 if sd > 0 else np.nan
    ac1 = np.corrcoef(r[:-1], r[1:])[0, 1] if sd > 0 else np.nan
    return np.array([sd, k, ac1, r.sum()])


def all_indicators(p):
    """78 індикаторів + 4 контрольні ряди для одного вікна цін (порядок — ALL_NAMES + CTRL_NAMES)."""
    return np.concatenate([entropies(p), mfdfa(p)[0], rqa(p), nvg(p), controls(p)])
