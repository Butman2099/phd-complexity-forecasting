"""Розрахунок індикаторів для всіх вікон трьох рядів частинами з контрольними точками (підрозділ 2.1: 19 059 вікон
S&P 500, 5 820 вікон BTC-USD і 9 739 вікон Brent).

Для кожного дня t від W − 1 до кінця ряду: 78 індикаторів, 4 контрольні величини, 17 мультифрактальних показників
з лінійними масштабами 10…W − 1 (перевірка чутливості S7) і h(q), q = −5…5 (основний варіант MF-DFA).
Частини по CHUNK вікон зберігаються в indicators/parts/{asset}_{k:03d}.parquet; готові частини пропускаються, тож
перерваний розрахунок продовжується з останньої контрольної точки.
Вихід: indicators/{SPX,BTC,BRENT}_indicators.parquet.
Запуск: python scripts/32_compute.py <worker_id> <n_workers>   (завдання розподіляються між процесами по колу)
        python scripts/32_compute.py merge                      (об'єднання частин)
"""

import importlib.util, sys, time, json, numpy as np, pandas as pd
from pathlib import Path

R = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('ind', R / 'scripts' / '30_indicators.py')
ind = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ind)
W = {'SPX': 250, 'BTC': 100, 'BRENT': 250}
CHUNK = 500
P = R / 'indicators' / 'parts'
P.mkdir(parents=True, exist_ok=True)
COLS = ind.ALL_NAMES + ind.CTRL_NAMES + ['MFlin_' + c for c in ind.MF_NAMES] + [f'h_q{q:+d}' for q in range(-5, 6)]


def jobs():
    """Список завдань (актив, номер частини, дні частини) для всіх трьох рядів."""
    out = []
    for a in ['SPX', 'BRENT', 'BTC']:
        n = len(pd.read_csv(R / 'data' / f'series_{a}.csv'))
        ts = np.arange(W[a] - 1, n)
        for k in range(int(np.ceil(len(ts) / CHUNK))):
            out.append((a, k, ts[k * CHUNK : (k + 1) * CHUNK]))
    return out


def run_chunk(a, k, ts):
    """Розрахунок однієї частини вікон і запис у indicators/parts (готова частина пропускається)."""
    f = P / f'{a}_{k:03d}.parquet'
    if f.exists():
        return 'skip'
    s = pd.read_csv(R / 'data' / f'series_{a}.csv', parse_dates=['date'])
    p = s.close.values
    w = W[a]
    rows = np.empty((len(ts), len(COLS)))
    for j, t in enumerate(ts):
        win = p[t - w + 1 : t + 1]
        main = ind.all_indicators(win)
        mfl, _ = ind.mfdfa(win, kind='lin')
        _, h = ind.mfdfa(win)
        rows[j] = np.concatenate([main, mfl, h])
    df = pd.DataFrame(rows, columns=COLS)
    df.insert(0, 't', ts)
    df.insert(1, 'date', s.date.values[ts])
    tmp = f.with_suffix('.tmp')
    df.to_parquet(tmp, index=False)
    tmp.rename(f)
    return 'done'


if __name__ == '__main__':
    if sys.argv[1] == 'merge':
        for a in W:
            parts = sorted(P.glob(f'{a}_*.parquet'))
            df = pd.concat([pd.read_parquet(x) for x in parts]).sort_values('t').reset_index(drop=True)
            df.to_parquet(R / 'indicators' / f'{a}_indicators.parquet', index=False)
            print(
                a,
                df.shape,
                df.date.min(),
                df.date.max(),
                'NaN share:',
                round(float(df[ind.ALL_NAMES].isna().mean().mean()), 4),
            )
        sys.exit()
    wid, nw = int(sys.argv[1]), int(sys.argv[2])
    J = [j for i, j in enumerate(jobs()) if i % nw == wid]
    log = open(R / 'indicators' / f'compute_log_w{wid}.txt', 'a')
    for a, k, ts in J:
        t0 = time.time()
        st = run_chunk(a, k, ts)
        log.write(f'{time.strftime("%H:%M:%S")} {a} part {k:03d} ({len(ts)} вікон) {st} {time.time() - t0:.0f} s\n')
        log.flush()
    log.write('FINISHED\n')
    log.close()
