"""Перевірка в межах режиму вибухового зростання (підрозділ 2.3), крок 1: щоденна причинна ознака режиму для трьох
ринків.

Правило те саме, що для ознаки B подій (bsadf.py, 04b_bubble.py), але вікно закінчується днем t: лог-ціни рядків
[t − M + 1; t], M = 2W; статистика S(t) = max BSADF за K = 60 останніх кінцевих точок; нуль — дикий бутстреп
(множники Радемахера, B = 499, зерно = t); F(t) = 1, якщо p < 0,05 і середній приріст на відрізку максимуму статистики
додатний. Використовуються лише ціни до дня t включно.
Обчислення BSADF повторює bsadf._bsadf_last (ті самі формули і порядок дій), але скомпільоване numba; випадкові
множники беруться з того самого генератора в тому самому порядку, тому результат збігається з
bsadf.explosive_test(logp, K=60, B=499, seed=t) (перевірка: режим check).
Запуск: python scripts/90_p4_regime.py run <SPX|BTC|BRENT>   → validation/p4/regime_<asset>.csv
        python scripts/90_p4_regime.py check                 → звірка з bsadf.explosive_test на випадкових днях і піках
"""

import sys, time, importlib.util, numpy as np, pandas as pd
from pathlib import Path
from numba import njit, prange

R = Path(__file__).resolve().parents[1]
W = {'SPX': 250, 'BTC': 100, 'BRENT': 250}
K = 60
B = 499
OUT = R / 'validation' / 'p4'


@njit(cache=True)
def _bsadf_max(y, w0, K):
    """max BSADF за K останніх кінцевих точок і середній приріст на відрізку максимуму (як bsadf._bsadf_last)."""
    m = len(y) - 1
    SX = np.zeros(m + 1)
    SY = np.zeros(m + 1)
    SXX = np.zeros(m + 1)
    SYY = np.zeros(m + 1)
    SXY = np.zeros(m + 1)
    for i in range(m):
        x = y[i]
        d = y[i + 1] - y[i]
        SX[i + 1] = SX[i] + x
        SY[i + 1] = SY[i] + d
        SXX[i + 1] = SXX[i] + x * x
        SYY[i + 1] = SYY[i] + d * d
        SXY[i + 1] = SXY[i] + x * d
    best = -np.inf
    drift = 0.0
    for e in range(m - K + 1, m + 1):
        tb = -np.inf
        db = 0.0
        for s in range(0, e - w0 + 1):
            n = float(e - s)
            sx = SX[e] - SX[s]
            sy = SY[e] - SY[s]
            sxx = SXX[e] - SXX[s] - sx * sx / n
            sxy = SXY[e] - SXY[s] - sx * sy / n
            syy = SYY[e] - SYY[s] - sy * sy / n
            rho = sxy / sxx
            rss = syy - rho * sxy
            if rss < 1e-300:
                rss = 1e-300
            se = np.sqrt(rss / (n - 2.0) / sxx)
            t = rho / se
            if t > tb:
                tb = t
                db = sy / n  # перший максимум, як np.argmax
        if tb > best:
            best = tb
            drift = db  # перший максимум серед кінцевих точок
    return best, drift


@njit(cache=True, parallel=True)
def _boot(y0, e, eta, w0, K):
    """Статистики на B бутстреп-рядах: y_b = [y0, y0 + cumsum(e·η_b)]."""
    Bn, m = eta.shape
    out = np.empty(Bn)
    for b in prange(Bn):
        yb = np.empty(m + 1)
        yb[0] = y0
        c = 0.0
        for i in range(m):
            c += e[i] * eta[b, i]
            yb[i + 1] = y0 + c
        out[b] = _bsadf_max(yb, w0, K)[0]
    return out


def explosive_fast(logp, K=K, B=B, seed=0):
    """Тест вибухового зростання (як bsadf.explosive_test) з BSADF, скомпільованим numba."""
    y = np.asarray(logp, float)
    M = len(y)
    w0 = int(np.floor((0.01 + 1.8 / np.sqrt(M)) * M))
    S, D = _bsadf_max(y, w0, K)
    d = np.diff(y)
    e = d - d.mean()
    rng = np.random.default_rng(seed)
    eta = rng.choice([-1.0, 1.0], size=(B, len(e)))  # той самий потік, що B послідовних викликів (перевірено в check)
    Sb = _boot(y[0], e, eta, w0, K)
    cv = np.quantile(Sb, 0.95)
    p = (1 + np.sum(Sb >= S)) / (B + 1)
    return float(S), float(cv), float(p), float(D)


def run(a):
    """Щоденна ознака режиму F(t) для ринку (validation/p4/regime_<asset>.csv)."""
    OUT.mkdir(parents=True, exist_ok=True)
    s = pd.read_csv(R / 'data' / f'series_{a}.csv')
    x = np.log(s.close.values)
    n = len(x)
    M = 2 * W[a]
    rows = []
    t0 = time.time()
    for t in range(M - 1, n):
        S, cv, p, D = explosive_fast(x[t + 1 - M : t + 1], seed=t)
        rows.append((t, s.date.iloc[t], S, cv, p, D, int((p < 0.05) and (D > 0))))
        if (t - M + 1) % 2000 == 0:
            print(a, t, n, round(time.time() - t0), 's', flush=True)
    o = pd.DataFrame(rows, columns=['t', 'date', 'S', 'cv95', 'p', 'drift', 'regime'])
    o.to_csv(OUT / f'regime_{a}.csv', index=False)
    print(a, 'днів з ознакою:', int(o.regime.sum()), 'з', len(o), '; час', round(time.time() - t0), 's', flush=True)


def check():
    """Звірка explosive_fast з bsadf.explosive_test на випадкових днях і на піках подій."""
    spec = importlib.util.spec_from_file_location('bs', R / 'scripts' / 'bsadf.py')
    bs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bs)
    # 1) потік випадкових множників: один виклик розміру (B, m) = B послідовних викликів розміру m
    r1 = np.random.default_rng(7)
    r2 = np.random.default_rng(7)
    a1 = r1.choice([-1.0, 1.0], size=(B, 499))
    a2 = np.stack([r2.choice([-1.0, 1.0], size=499) for _ in range(B)])
    print('потік множників збігається:', bool(np.array_equal(a1, a2)))
    # 2) випадкові дні
    rng = np.random.default_rng(1)
    mx = 0.0
    neq = 0
    tot = 0
    for a in W:
        x = np.log(pd.read_csv(R / 'data' / f'series_{a}.csv').close.values)
        M = 2 * W[a]
        for t in rng.choice(np.arange(M - 1, len(x)), size=25, replace=False):
            r0 = bs.explosive_test(x[t + 1 - M : t + 1], K=K, B=B, seed=int(t))
            r1_ = explosive_fast(x[t + 1 - M : t + 1], seed=int(t))
            mx = max(mx, max(abs(u - v) for u, v in zip(r0, r1_)))
            neq += r0[2] != r1_[2]
            tot += 1
    print('випадкові дні:', tot, '; найбільша абсолютна різниця (S, cv, p, приріст):', mx, '; різних p:', neq)
    # 3) піки подій: відтворення ознаки B каталогу
    m = pd.read_csv(R / 'events' / 'catalog_main_final.csv')
    bad = 0
    k = 0
    for r in m.itertuples():
        if not np.isfinite(r.p):
            continue
        s = pd.read_csv(R / 'data' / f'series_{r.asset}.csv')
        x = np.log(s.close.values)
        M = 2 * W[r.asset]
        ipk = int(np.flatnonzero(s.date.values == str(r.major_peak)[:10])[0])
        S, cv, p, D = explosive_fast(x[ipk + 1 - M : ipk + 1], seed=ipk)
        k += 1
        if abs(S - r.S) > 1e-9 or abs(p - r.p) > 1e-12 or ((p < 0.05) and (D > 0)) != bool(r.bubble2):
            bad += 1
            print('розбіжність', r.event_id, S, r.S, p, r.p)
    print('події з тестом у каталозі:', k, '; розбіжностей:', bad)


if __name__ == '__main__':
    if sys.argv[1] == 'run':
        run(sys.argv[2])
    elif sys.argv[1] == 'check':
        check()
