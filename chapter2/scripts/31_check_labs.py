"""Звірка реалізацій індикаторів з кодом лабораторних робіт посібника і замір часу (підрозділ 2.1: розбіжність
не більше 3·10⁻¹²).

Контрольні приклади (дані — як у лабораторних роботах; до репозиторію не входять):
  лаб. 3  — RQA: DJIA 1993–2021, W = 250 (код лаб. 3: ret_type = 6, m = 1, τ = 1, ε = 0,3);
  лаб. 7  — MF-DFA: WTI (FRED DCOILWTICO) 1986–2023, W = 500, крок 5 (fathon, ret_type = 4, масштаби 10…W − 1);
  лаб. 14 — граф видимості: BTC-USD до 01.12.2023, W = 250 (код NetworkX лаб. 14);
  ентропії — перехресна звірка ApEn, SampEn і PermEn з NeuroKit2.
Вихід: indicators/check_labs.csv, indicators/timing.csv.
Запуск: python scripts/31_check_labs.py
"""

import importlib.util, time, sys, numpy as np, pandas as pd, networkx as nx
from pathlib import Path

R = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('ind', R / 'scripts' / '30_indicators.py')
ind = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ind)
import neurokit2 as nk, fathon
from fathon import fathonUtils as fu
from scipy.integrate import cumulative_trapezoid
from ts2vg import NaturalVG

rng = np.random.default_rng(42)
rows = []


def rec(block, name, ours, lab, note=''):
    """Запис порівняння: найбільша абсолютна і відносна розбіжність між нашою реалізацією і кодом лабораторної."""
    ours = np.asarray(ours, float)
    lab = np.asarray(lab, float)
    ok = ~np.isnan(ours) & ~np.isnan(lab)
    d = np.abs(ours[ok] - lab[ok])
    scale = np.maximum(np.abs(lab[ok]), 1e-12)
    rows.append(
        dict(
            block=block,
            indicator=name,
            n=int(ok.sum()),
            max_abs_diff=d.max() if len(d) else np.nan,
            max_rel_diff=(d / scale).max() if len(d) else np.nan,
            corr=np.corrcoef(ours[ok], lab[ok])[0, 1] if ok.sum() > 2 and np.std(lab[ok]) > 0 else np.nan,
            note=note,
        )
    )


def transformation(signal, ret_type):  # дослівно з коду лаб. 3, 7, 14
    """Перетворення ряду з коду лабораторних робіт (ret_type: 4 — стандартизовані доходності тощо)."""
    for_rec = signal.copy()
    if ret_type == 4:
        for_rec = for_rec.pct_change()
        for_rec -= for_rec.mean()
        for_rec /= for_rec.std()
    elif ret_type == 6:
        for_rec -= for_rec.mean()
        for_rec /= for_rec.std()
    return for_rec.dropna().values.flatten()


# ---------------- лаб. 3: RQA
dji = pd.read_csv(R / 'indicators' / 'lab3_DJI_1993_2022.csv', index_col=0, parse_dates=True).iloc[:, 0].dropna()
W = 250
idx = rng.choice(len(dji) - W, 150, replace=False)
lab = []
our = []
for i in idx:
    fr = dji.iloc[i : i + W].copy()
    r, _ = nk.complexity_rqa(transformation(fr, 6), delay=1, dimension=1, tolerance=0.3)
    g = lambda k: float(r[k].iloc[0])
    lab.append(
        [
            g('RecurrenceRate'),
            g('Determinism'),
            g('Divergence'),
            g('L'),
            g('LEn'),
            g('Laminarity'),
            g('TrappingTime'),
            g('VEn'),
            g('WEn'),
            g('W'),
            1.0 / g('VMax'),
            1.0 / g('WMax'),
            g('DeteRec'),
            g('Laminarity') / g('Determinism'),
            g('DiagRec'),
        ]
    )
    our.append(ind.rqa(fr.values))
lab, our = np.array(lab), np.array(our)
for j, nm in enumerate(ind.RQA_NAMES):
    rec('RQA (лаб. 3, DJIA)', nm, our[:, j], lab[:, j])
print('RQA ok', flush=True)

# ---------------- лаб. 7: MF-DFA
wti = pd.read_csv(R / 'indicators' / 'lab7_DCOILWTICO.csv', index_col=0, parse_dates=True).iloc[:, 0]
wti = pd.to_numeric(wti, errors='coerce').dropna()
wti[wti < 0] = 5
W = 500
nq = np.arange(-5, 6)
sc = fu.linRangeByStep(10, W - 1)
starts = np.arange(0, len(wti) - W, 5)
idx = rng.choice(starts, 120, replace=False)
labH, ourH, labI, ourI, ourIlog = [], [], [], [], []
for i in idx:
    fr = wti.iloc[i : i + W].copy()
    x = transformation(fr, 4)
    pm = fathon.MFDFA(fu.toAggregated(x))
    n, F = pm.computeFlucVec(sc, nq, revSeg=True, polOrd=1)
    Hq, _ = pm.fitFlucVec()
    tau = nq * Hq - 1
    alpha = np.gradient(tau, nq, edge_order=2)
    f = nq * alpha - tau
    Cq = -np.gradient(alpha, nq, edge_order=2)
    Ca = cumulative_trapezoid(np.abs(Cq), nq, initial=0)[-1]
    a0 = alpha[np.nanargmax(f)]
    dR = alpha.max() - a0
    dL = a0 - alpha.min()
    Dq = np.zeros(len(nq))
    Dq[nq != 1] = tau[nq != 1] / (nq[nq != 1] - 1)
    Dq[nq == 1] = -tau[nq == 1]
    D2_lab = (2 * alpha[nq == 2] - f[np.where(alpha[nq == 2])])[0]
    hfi = np.sum(np.gradient(np.gradient(Hq, nq, edge_order=2), nq, edge_order=2) ** 2) / (2 * 5 + 2)
    acf = np.sum(np.gradient(Hq, edge_order=2) ** 2 / np.gradient(nq, edge_order=2))
    labI.append(
        [
            alpha.max() - alpha.min(),
            f[-1] - f[0],
            alpha.max(),
            alpha.min(),
            alpha.mean(),
            a0,
            dR,
            dL,
            (dL - dR) / (dL + dR),
            dR - dL,
            f[nq == 1][0],
            D2_lab,
            hfi,
            acf,
            Ca,
            (Dq[nq == -5] - Dq[nq == 0])[0],
            (Dq[nq == 0] - Dq[nq == 5])[0],
        ]
    )
    labH.append(Hq)
    # наша реалізація в режимі лаб. 7 (прості доходності, лінійні масштаби 10…W − 1)
    xs = ind.zs(np.diff(fr.values) / fr.values[:-1])
    Fo = ind.fluct(xs, np.arange(10, W))
    h = np.array([np.polyfit(np.log(np.arange(10, W)), np.log(Fo[k]), 1)[0] for k in range(11)])
    ourH.append(h)
    ourI.append(ind.mfdfa_from_h(h))
labH, ourH, labI, ourI = map(np.array, (labH, ourH, labI, ourI))
for k, q in enumerate(nq):
    rec('MF-DFA h(q) (лаб. 7, WTI, fathon)', f'h(q={q})', ourH[:, k], labH[:, k])
for j, nm in enumerate(ind.MF_NAMES):
    rec(
        'MF-DFA показники (лаб. 7, WTI)',
        nm,
        ourI[:, j],
        labI[:, j],
        'лаб. 7: D2 = 2α(2) − f(α(−5)) — помилка індексу; у нас D2 = τ(2) = 2h(2) − 1' if nm == 'D2' else '',
    )
print('MF ok', flush=True)

# ---------------- лаб. 14: граф видимості
btc = pd.read_csv(R / 'data' / 'raw_BTC-USD_yahoo.csv', skiprows=[1, 2], index_col=0, parse_dates=True)['Close'].astype(
    float
)
btc = btc.loc[:'2023-11-30']
W = 250
idx = rng.choice(len(btc) - W, 60, replace=False)


def lab14(fragm):
    """Міри графа видимості за кодом лаб. 14 (NetworkX) для одного вікна."""
    g = NaturalVG(directed=None).build(fragm)
    G = g.as_networkx()
    s = nx.adjacency_spectrum(G).real
    ss = np.sort(s)
    alg = nx.algebraic_connectivity(G, normalized=True, method='tracemin_lu')
    lm = float(max(s))
    n = G.number_of_nodes()
    c = (lm - 2 * np.cos(np.pi / (n + 1))) / (n - 1 - 2 * np.cos(np.pi / (n + 1)))
    out = [
        alg,
        np.sum(np.abs(s)),
        np.max(np.abs(s)),
        ss[-1] - ss[-2],
        np.mean(s**3),
        np.log(np.mean(np.exp(s))),
        4 * c * (1 - c),
    ]
    out += [
        max(dict(G.degree()).values()),
        np.mean(list(nx.eigenvector_centrality_numpy(G).values())),
        np.mean(list(nx.closeness_centrality(G).values())),
        np.mean(list(nx.information_centrality(G).values())),
        np.max(list(nx.betweenness_centrality(G).values())),
        np.mean(list(nx.harmonic_centrality(G).values())),
    ]
    Gd = NaturalVG(directed='left_to_right').build(fragm).as_networkx()
    out += [
        nx.degree_pearson_correlation_coefficient(Gd),
        np.mean(list(nx.average_degree_connectivity(Gd, source='in', target='in').values())),
    ]
    out += [
        nx.average_clustering(G),
        nx.transitivity(G),
        np.mean(list(nx.square_clustering(G).values())),
        nx.density(G),
        nx.diameter(G),
        nx.radius(G),
        nx.local_efficiency(G),
        nx.global_efficiency(G),
        nx.average_shortest_path_length(G),
    ]
    # малосвітовість за лаб. 14 (10 однакових графів Ердеша–Реньї з seed = 0 → фактично один граф)
    V, E = G.number_of_nodes(), G.number_of_edges()
    er = nx.gnm_random_graph(V, E, 0)
    if nx.is_connected(er):
        sw = (nx.average_clustering(G) / nx.average_clustering(er)) / (
            nx.average_shortest_path_length(G) / nx.average_shortest_path_length(er)
        )
    else:
        sw = np.nan
    T = nx.minimum_spanning_tree(G)
    order = list(nx.dfs_preorder_nodes(T, 0)) + [0]
    path = [0]
    for i in range(len(order) - 1):
        path.pop()
        path += nx.dijkstra_path(G, order[i], order[i + 1])
    out += [sw, len(path)]
    return out


lab, our = [], []
t_lab = t_our = 0
for i in idx:
    fr = btc.iloc[i : i + W].values
    t = time.perf_counter()
    lab.append(lab14(fr))
    t_lab += time.perf_counter() - t
    t = time.perf_counter()
    our.append(ind.nvg(fr))
    t_our += time.perf_counter() - t
lab, our = np.array(lab, float), np.array(our, float)
for j, nm in enumerate(ind.NVG_NAMES):
    rec(
        'Граф видимості (лаб. 14, BTC)',
        nm,
        our[:, j],
        lab[:, j],
        'аналітичні еталони випадкового графа замість одного графа Ердеша–Реньї (seed = 0)' if nm == 'SmallW' else '',
    )
print('NVG ok', t_lab / len(idx), t_our / len(idx), flush=True)

# ---------------- ентропії: перехресна звірка з NeuroKit2
spx = pd.read_csv(R / 'data' / 'series_SPX.csv', parse_dates=['date']).close.values
idx = rng.choice(len(spx) - 250, 100, replace=False)
a, b, c_, d_, e_, f_ = [], [], [], [], [], []
for i in idx:
    p = spx[i : i + 250]
    s = ind.zs(p)
    E = ind.entropies(p)
    a.append(E[0])
    b.append(nk.entropy_approximate(s, delay=1, dimension=2, tolerance=0.2)[0])
    c_.append(E[1])
    d_.append(nk.entropy_sample(s, delay=1, dimension=2, tolerance=0.2)[0])
    e_.append(E[5])
    f_.append(nk.entropy_permutation(s, delay=1, dimension=3, normalize=True)[0])
rec('Ентропії (NeuroKit2)', 'ApEn', a, b)
rec('Ентропії (NeuroKit2)', 'SampEn', c_, d_)
rec('Ентропії (NeuroKit2)', 'PermEn', e_, f_)
C = pd.DataFrame(rows)
C.to_csv(R / 'indicators' / 'check_labs.csv', index=False)
pd.set_option('display.width', 200)
pd.set_option('display.max_rows', 200)
print(C.round(6).to_string())

# ---------------- замір часу (мс на вікно)
tm = []
for asset, W in [('SPX', 250), ('BTC', 100)]:
    s = pd.read_csv(R / 'data' / f'series_{asset}.csv').close.values
    idx = rng.choice(len(s) - W, 40, replace=False)
    for blk, fn in [
        ('ентропії (20)', ind.entropies),
        ('MF-DFA (17), лог-масштаби', lambda p: ind.mfdfa(p)),
        ('MF-DFA, масштаби лаб. 7', lambda p: ind.mfdfa(p, kind='lin')),
        ('RQA (15)', ind.rqa),
        ('граф видимості (26)', ind.nvg),
        ('контрольні ряди (4)', ind.controls),
    ]:
        fn(s[idx[0] : idx[0] + W])
        t = time.perf_counter()
        for i in idx:
            fn(s[i : i + W])
        tm.append(dict(W=W, block=blk, ms_per_window=1000 * (time.perf_counter() - t) / len(idx)))
tm.append(dict(W=250, block='граф видимості, код лаб. 14 (NetworkX)', ms_per_window=1000 * t_lab / 60))
T = pd.DataFrame(tm)
T.to_csv(R / 'indicators' / 'timing.csv', index=False)
print(T.round(1).to_string())
