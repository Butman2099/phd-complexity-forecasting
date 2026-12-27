"""Числа підрозділу 2.3 про шість подій у двох вікнах і дані рисунків 2.14, 2.15, 2.20.

Для кожної події беруться два вікна завдовжки W: перед подією [t0 − W; t0 − 1] і з першими 20 днями падіння
[t0 + 20 − W; t0 + 19], тобто крайні вікна двох відрізків, які порівнює статистика реакції (2.36).
  validation/ch23_windows.csv    — 15 мір RQA шести подій (рис. 2.14) у двох вікнах; значення звірено з рядом
                                   індикаторів;
  validation/ch23_vg_windows.csv — природний граф видимості двох подій (рис. 2.15): кількість ребер, середня й медіанна
                                   довжина, частка ребер, довших за 10 днів, найбільший ступінь і три
                                   вершини-концентратори, а також міри графа з ряду індикаторів (щільність, середня
                                   довжина шляху, діаметр тощо);
  validation/ch23_heat_auc.csv   — AUC 78 індикаторів у 12 умовах рис. 2.20 (перед подією за ринками і групами подій,
                                   реакція на подію).
Функції ev, windows, recmat, vg_edges, heat_data використовує також 81_figs_22_23.py.
Вхід: data/series_*.csv, events/catalog_main_final.csv, indicators/*_indicators.parquet, validation/results_main.csv,
results_pooled.csv, bubble_groups.csv, reaction_main.csv, ch22_simgroups.csv.
Запуск: python scripts/72_ch23_windows.py
"""

import importlib.util, numpy as np, pandas as pd
from pathlib import Path

R = Path(__file__).resolve().parents[1]
V = R / 'validation'
spec = importlib.util.spec_from_file_location('ind', R / 'scripts' / '30_indicators.py')
ind = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ind)
CAT = pd.read_csv(R / 'events' / 'catalog_main_final.csv', parse_dates=['t0', 't1', 'peak', 'trough'])
SER = {a: pd.read_csv(R / 'data' / f'series_{a}.csv', parse_dates=['date']) for a in ['SPX', 'BTC', 'BRENT']}
IND = {a: pd.read_parquet(R / 'indicators' / f'{a}_indicators.parquet').set_index('t') for a in ['SPX', 'BTC', 'BRENT']}
W = {'SPX': 250, 'BTC': 100, 'BRENT': 250}
H_R = 20  # перші 20 днів падіння (як у статистиці реакції (2.36))
EV13 = ['SPX-23', 'SPX-42', 'BTC-15', 'BTC-18', 'BRENT-15', 'BRENT-17']  # події рис. 2.14
EV14 = ['BTC-15', 'SPX-42']  # події рис. 2.15


def ev(eid):
    """(рядок каталогу, актив, індекс початку ядра i0) події."""
    r = CAT[CAT.event_id == eid].iloc[0]
    return r, r.asset, int(r.i0)


def windows(a, i0):
    """Вікно до події [t0 − W; t0 − 1] і вікно з першими 20 днями падіння [t0 + 20 − W; t0 + 19] (індекси ряду)."""
    w = W[a]
    return (i0 - w, i0), (i0 + H_R - w, i0 + H_R)


def recmat(p):
    """Рекурентна матриця вікна (m = 1, ε = 0,3 стандартизованої ціни) і стандартизований ряд."""
    s = ind.zs(p)
    d = np.abs(s[:, None] - s[None, :])
    return (d <= 0.3).astype(float), s


def vg_edges(p):
    """Ребра природного графа видимості (пари індексів i < j)."""
    from ts2vg import NaturalVG

    E = np.array(NaturalVG().build(np.asarray(p, float)).edges)[:, :2].astype(int)
    E = np.unique(np.sort(E, 1), axis=0)
    return E


def heat_data():
    """12 умов рис. 2.20: AUC, p і p_БХ індикаторів перед подією (ринки, групи, бульбашка) і реакції."""
    m = pd.read_csv(V / 'results_main.csv')
    m = m[m.group == 'all']
    po = pd.read_csv(V / 'results_pooled.csv')
    po = po[po.level == 'raw']
    bu = pd.read_csv(V / 'bubble_groups.csv')
    bu = bu[bu.level == 'raw']
    re = pd.read_csv(V / 'reaction_main.csv')
    re = re[(re.group == 'all') & (re.paradigm != 'контрольний')]
    cols = []
    for a in ['SPX', 'BTC', 'BRENT']:
        cols.append((f'pre_{a}', m[m.asset == a].set_index('indicator')))
    for g in ['crash', 'critical', 'endo', 'exo']:
        cols.append((f'pool_{g}', po[po.group == g].set_index('indicator')))
    for g in ['bubble', 'no_bubble']:
        cols.append((f'bub_{g}', bu[bu.group == g].set_index('indicator')))
    for a in ['SPX', 'BTC', 'BRENT']:
        cols.append((f'react_{a}', re[re.asset == a].set_index('indicator')))
    return cols


def rqa_windows():
    """15 мір RQA шести подій у двох вікнах (рис. 2.14)."""
    rows = []
    for eid in EV13:
        r, a, i0 = ev(eid)
        p = SER[a].close.values
        (b0, e0), (b1, e1) = windows(a, i0)
        for tag, (b, e) in [('pre', (b0, e0)), ('fall', (b1, e1))]:
            v = ind.rqa(p[b:e])
            chk = IND[a].loc[e - 1, ind.RQA_NAMES].values.astype(float)  # той самий день у ряді індикаторів
            assert np.allclose(v, chk, equal_nan=True, rtol=1e-6), (eid, tag)
            rows.append(
                dict(
                    event_id=eid,
                    asset=a,
                    window=tag,
                    t_end=str(SER[a].date[e - 1].date()),
                    **dict(zip(ind.RQA_NAMES, v)),
                )
            )
    D = pd.DataFrame(rows)
    D.to_csv(V / 'ch23_windows.csv', index=False)
    print(D[['event_id', 'window', 't_end', 'RR', 'DET', 'L', 'LAM', 'TT', 'LEn', 'DIV', 'Wavg']].round(3).to_string())


def vg_windows():
    """Природний граф видимості двох подій у двох вікнах (рис. 2.15)."""
    out = []
    for eid in EV14:
        r, a, i0 = ev(eid)
        p = SER[a].close.values
        dates = SER[a].date
        for tag, (b, e) in [('pre', windows(a, i0)[0]), ('fall', windows(a, i0)[1])]:
            y = p[b:e]
            E = vg_edges(y)
            n = len(y)
            deg = np.bincount(E.ravel(), minlength=n)
            ln = E[:, 1] - E[:, 0]
            t = np.arange(b, e) - i0
            hub = np.argsort(deg)[-3:]
            Iv = IND[a].loc[e - 1]
            out.append(
                dict(
                    event_id=eid,
                    window=tag,
                    t_end=str(dates[e - 1].date()),
                    n_edges=len(E),
                    mean_len=ln.mean(),
                    med_len=np.median(ln),
                    share_len_gt10=(ln > 10).mean(),
                    deg_max=int(deg.max()),
                    hub_days=';'.join(str(int(t[h])) for h in hub[::-1]),
                    hub_dates=';'.join(str(dates[b + h].date()) for h in hub[::-1]),
                    Density=Iv.Density,
                    ApLen=Iv.ApLen,
                    Diameter=Iv.Diameter,
                    SmallW=Iv.SmallW,
                    Energy=Iv.Energy,
                    AvgClust=Iv.AvgClust,
                )
            )
    D = pd.DataFrame(out)
    D.to_csv(V / 'ch23_vg_windows.csv', index=False)
    print(D.round(3).to_string())


def heat_auc():
    """AUC 78 індикаторів у 12 умовах (рис. 2.20); рядки впорядковано за групами схожості, як на рисунку."""
    G = pd.read_csv(V / 'ch22_simgroups.csv', dtype={'part': str})
    order = []
    for gk in dict.fromkeys(G.group):
        sub = G[G.group == gk]
        sub = (
            sub.sort_values(['sign', 'paradigm', 'indicator'], ascending=[False, True, True])
            if not gk.startswith('X')
            else sub
        )
        order += [c for c in sub.indicator]
    cols = heat_data()
    A = np.array([[d.loc[c, 'auc'] for _, d in cols] for c in order])
    pd.DataFrame(A, index=order, columns=[k for k, _ in cols]).to_csv(V / 'ch23_heat_auc.csv')


if __name__ == '__main__':
    rqa_windows()
    vg_windows()
    heat_auc()
