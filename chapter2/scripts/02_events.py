"""Бібліотека виділення і класифікації кризових подій (підрозділ 2.1, формули (2.1)–(2.4), рис. 2.1).

Використовують 03_calibrate.py, 03b_joint.py, 04_catalog.py.
ε-просідання (Filimonov, Sornette, 2015): зигзаг на ln P з допуском ε = ε0·σ_d(t_p), де σ_d — стандартне відхилення
денних лог-доходностей у вікні W, що закінчується днем t (формули (2.1)–(2.2)).
Ядро падіння [t0; t1] — відрізок усередині просідання з max z(a, b) = (x_a − x_b)/(σ_d(a)·√(b − a)),
b − a ≥ min(T_min, t_tr − t_p) (формула (2.3)); T = t1 − t0, D = x_t0 − x_t1, m3 = min r_t/σ_d(t0) у ядрі.
Клас (формула (2.4)): кваліфікована подія — z ≥ z_k; крах — z ≥ z_c, T ≤ T_c, m3 ≤ −3; решта — критична подія.
Декластеризація (classify): пригнічення немаксимумів з пріоритетом «крах, далі D/σ_d»; подія головна, якщо між її ядром
і ядрами вже відібраних головних подій щонайменше L рядків; решта — супутні.
Зіставлення з каталогами попередніх праць автора (match): перетин ядра з інтервалом старої події з допуском ±3 дні.
"""

import numpy as np, pandas as pd, itertools, json
from pathlib import Path

R = Path(__file__).resolve().parents[1]
W = {'SPX': 250, 'BTC': 100, 'BRENT': 250}
PREV = {'SPX': 'DJIA', 'BTC': 'BTC', 'BRENT': 'WTI'}


def load(name):
    """Ряд цін закриття активу (індекс — дати)."""
    s = pd.read_csv(R / 'data' / f'series_{name}.csv', parse_dates=['date']).set_index('date')['close']
    return s


def zigzag(x, sig, eps0):
    """Повертає список (i_peak, i_trough) просідань. x — log-ціни, sig — σ_d(t) (причинна)."""
    n = len(x)
    out = []
    hi = lo = 0
    mode = None
    for t in range(1, n):
        if mode is None:
            if x[t] > x[hi]:
                hi = t
            if x[t] < x[lo]:
                lo = t
            if x[hi] - x[t] > eps0 * sig[hi] and hi < t:
                mode = 'down'
                lo = t
                pk = hi
            elif x[t] - x[lo] > eps0 * sig[lo] and lo < t:
                mode = 'up'
                hi = t
        elif mode == 'up':
            if x[t] >= x[hi]:
                hi = t
            elif x[hi] - x[t] > eps0 * sig[hi]:
                mode = 'down'
                pk = hi
                lo = t
        else:  # down
            if x[t] <= x[lo]:
                lo = t
            elif x[t] - x[lo] > eps0 * sig[pk]:
                out.append((pk, lo))
                mode = 'up'
                hi = t
    if mode == 'down' and lo > pk:
        out.append((pk, lo))  # незавершене просідання наприкінці ряду
    return out


def drawdowns(name, eps0, tmin=1):
    """ε-просідання і їх найінтенсивніший відрізок (ядро).
    Ядро [a; b] ⊆ [пік; дно] максимізує z(a, b) = (x_a − x_b) / (σ_d(a)·sqrt(b − a)) за умови b − a ≥ min(tmin, T_full),
    де σ_d(a) — SD денних лог-доходностей у W днях до a включно. Інтенсивність і дати події — за ядром;
    повне ε-просідання (пік → дно) зберігається для зіставлення з попередніми каталогами."""
    p = load(name)
    x = np.log(p.values)
    r = np.diff(x, prepend=np.nan)
    Wn = W[name]
    sig_z = pd.Series(r).rolling(Wn, min_periods=Wn).std().values
    sig = np.where(np.isnan(sig_z), pd.Series(r).expanding(20).std().values, sig_z)  # лише для зигзагу на початку ряду
    rows = []
    for pk, tr in zigzag(x, sig, eps0):
        if np.isnan(sig_z[pk]):
            continue  # немає повного вікна W до піку
        seg = x[pk : tr + 1]
        sg = sig_z[pk : tr + 1]
        a_idx, b_idx = np.triu_indices(
            len(seg), k=min(tmin, tr - pk)
        )  # коротше за T_min просідання — ядро = все просідання
        zz = (seg[a_idx] - seg[b_idx]) / (sg[a_idx] * np.sqrt(b_idx - a_idx))
        k = int(np.nanargmax(zz))
        a, b = pk + a_idx[k], pk + b_idx[k]
        s = sig_z[a]
        D = x[a] - x[b]
        T = b - a
        rows.append(
            dict(
                peak=p.index[pk],
                trough=p.index[tr],
                i_peak=pk,
                i_trough=tr,
                D_full=x[pk] - x[tr],
                drop_full_pct=100 * (1 - np.exp(-(x[pk] - x[tr]))),
                T_full=tr - pk,
                t0=p.index[a],
                t1=p.index[b],
                i0=a,
                i1=b,
                P0=p.values[a],
                P1=p.values[b],
                D=D,
                drop_pct=100 * (1 - np.exp(-D)),
                T=T,
                sigma_d=s,
                z=D / (s * np.sqrt(T)),
                m3=np.min(r[a + 1 : b + 1]) / s,
            )
        )
    return pd.DataFrame(rows)


def classify(dd, zk, zc, Tc, L):
    """Класифікація і декластеризація: головні події відбираються в порядку пріоритету
    (крах > критична, далі за z) так, щоб між будь-якими двома головними подіями було не менше L днів
    (від дна однієї до піку іншої); решта кваліфікованих просідань — супутні (прив'язуються до найближчої головної)."""
    q = dd[dd.z >= zk].copy().reset_index(drop=True)
    q['cls'] = np.where((q.z >= zc) & (q['T'] <= Tc) & (q.m3 <= -3), 'crash', 'critical')
    q['prio'] = (q.cls == 'crash').astype(int) * 1000 + q.D / q.sigma_d  # пріоритет: крах, далі величина падіння в σ_d
    order = np.argsort(-q.prio.values)
    pk, tr = q.i0.values, q.i1.values
    main = np.zeros(len(q), bool)
    sel = []
    for i in order:
        ok = True
        for j in sel:
            gap = pk[i] - tr[j] if pk[i] > tr[j] else pk[j] - tr[i]
            if gap < L:
                ok = False
                break
        if ok:
            main[i] = True
            sel.append(i)
    q['main'] = main
    # прив'язка супутніх подій до найближчої головної (за відстанню між інтервалами)
    ep = np.empty(len(q), int)
    sel_sorted = sorted(sel, key=lambda k: pk[k])
    idx_of = {k: n for n, k in enumerate(sel_sorted)}
    for i in range(len(q)):
        d = [max(pk[i] - tr[j], pk[j] - tr[i], 0) for j in sel_sorted]
        ep[i] = idx_of[sel_sorted[int(np.argmin(d))]] if sel_sorted else -1
    q['episode'] = ep
    return q


def match(q, prev, tol=3):
    """Збіг: інтервали [пік; дно] і [start; end] перетинаються з допуском tol днів.
    recall_any — стара подія збігається з будь-яким кваліфікованим просіданням; recall — з головною подією;
    precision — частка головних подій у межах проміжку старого каталогу, що збігаються зі старою подією."""
    tol = pd.Timedelta(tol, unit='D')
    m = []
    for _, e in prev.iterrows():
        hit = q[(q.t0 <= e.end + tol) & (q.t1 >= e.start - tol)]  # збіг за ядром події
        hm = hit[hit.main]
        if len(hit):
            h = (hm if len(hm) else hit).assign(mag=lambda d: d.D / d.sigma_d).sort_values('mag').iloc[-1]
            m.append(
                dict(
                    no=e.no,
                    matched=True,
                    matched_main=len(hm) > 0,
                    new_cls=h.cls,
                    new_peak=h.peak,
                    new_trough=h.trough,
                    z=h.z,
                    T=h['T'],
                    drop=h.drop_pct,
                    episode=h.episode,
                )
            )
        else:
            m.append(dict(no=e.no, matched=False, matched_main=False))
    m = pd.DataFrame(m)
    span0, span1 = prev.start.min() - pd.Timedelta(30, unit='D'), prev.end.max() + pd.Timedelta(30, unit='D')
    mains = q[q.main & (q.t0 >= span0) & (q.t1 <= span1)]
    hitm = 0
    for _, h in mains.iterrows():
        if ((prev.start - tol <= h.t1) & (prev.end + tol >= h.t0)).any():
            hitm += 1
    prec = hitm / len(mains) if len(mains) else 0
    rec = m.matched_main.mean()
    rec_any = m.matched.mean()
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0
    mm = m[m.matched].merge(prev[['no', 'old_class']], on='no')
    if len(mm):
        po = (mm.new_cls == mm.old_class).mean()
        pc = (mm.new_cls == 'crash').mean() * (mm.old_class == 'crash').mean() + (mm.new_cls == 'critical').mean() * (
            mm.old_class == 'critical'
        ).mean()
        kappa = (po - pc) / (1 - pc) if pc < 1 else np.nan
    else:
        po = kappa = np.nan
    return (
        dict(
            recall_any=rec_any,
            recall=rec,
            precision=prec,
            f1=f1,
            n_prev=len(m),
            n_main_span=len(mains),
            cls_acc=po,
            kappa=kappa,
        ),
        m,
    )


def prev_for(name):
    """Події каталогу попередньої праці автора для ринку, що мають повне вікно W до початку."""
    pc = pd.read_csv(R / 'events' / 'prev_catalogs.csv', parse_dates=['start', 'end'])
    pc = pc[pc.market == PREV[name]].copy()
    s = load(name)
    first_ok = s.index[W[name]]  # події з повним вікном W до початку
    pc = pc[(pc.start >= first_ok)]
    return pc


if __name__ == '__main__':
    import sys

    EPS = [float(a) for a in sys.argv[1].split(',')] if len(sys.argv) > 1 else [1.0, 1.5, 2.0, 2.5, 3.0, 4.0]
    TAG = sys.argv[2] if len(sys.argv) > 2 else 'all'
    ZK = [1.5, 2.0, 2.5, 3.0]
    ZC = [3.0, 3.5, 4.0, 4.5, 5.0, 6.0]
    TC = [10, 15, 20, 30, 45, 60]
    LM = [1.0, 1.5, 2.0]
    DD = {(n, e): drawdowns(n, e) for n in W for e in EPS}
    PV = {n: prev_for(n) for n in W}
    res = []
    for e, zk, zc, tc, lm in itertools.product(EPS, ZK, ZC, TC, LM):
        if zc <= zk:
            continue
        row = dict(eps0=e, zk=zk, zc=zc, Tc=tc, Lmult=lm)
        for n in W:
            q = classify(DD[(n, e)], zk, zc, tc, int(lm * W[n]))
            st, _ = match(q, PV[n])
            for k, v in st.items():
                row[f'{n}_{k}'] = v
        row['F1_macro'] = np.mean([row[f'{n}_f1'] for n in W])
        row['rec_macro'] = np.mean([row[f'{n}_recall'] for n in W])
        row['kappa_macro'] = np.nanmean([row[f'{n}_kappa'] for n in W])
        row['acc_macro'] = np.nanmean([row[f'{n}_cls_acc'] for n in W])
        res.append(row)
    res = pd.DataFrame(res)
    res.to_csv(R / 'events' / f'calibration_grid_{TAG}.csv', index=False)
    print(len(res), 'configs')
    cols = ['eps0', 'zk', 'zc', 'Tc', 'Lmult', 'F1_macro', 'rec_macro', 'kappa_macro', 'acc_macro'] + [
        f'{n}_{k}' for n in W for k in ('recall_any', 'recall', 'precision', 'n_main_span', 'kappa')
    ]
    print(res.sort_values('F1_macro', ascending=False)[cols].head(25).round(3).to_string())
